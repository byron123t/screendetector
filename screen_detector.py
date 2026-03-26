"""
screen_detector.py — YOLO-World open-vocabulary screen detection for video frames.

Pipeline (crop-first):
  1. Every raw frame is passed through YOLO-World to locate screen regions.
  2. Frames with no detections are skipped.
  3. The largest detected screen is cropped from each remaining frame.
  4. ORB / LPIPS / pixel-diff novelty detection and Laplacian blur scoring run
     on those crops — not on the full frame — so that the similarity signal
     reflects changes in *screen content* rather than camera motion or
     background variation.
  5. A sliding window picks the sharpest crop when novelty exceeds the
     threshold, and a ScreenDetectionResult is emitted.

Typical use:
    results = detect_screens_in_video("recording.mp4", screens_only=True)
    for r in results:
        print(f"[{r.timestamp:.1f}s] {len(r.detections)} screen(s) found")
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Generator, Iterable, Optional, Sequence, Union

import cv2
import numpy as np

from blur_detection import (
    BlurDetector,
    FrameResult,
    LPIPSNoveltyDetector,
    NoveltyMethod,
    ORBNoveltyDetector,
    PixelDiffNoveltyDetector,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# YOLO-World uses CLIP text embeddings, so label phrasing matters.
# "smartphone screen" performs poorly — CLIP associates phone images with
# "cell phone" (the COCO class name) and "phone screen" rather than "smartphone".
# Two labels are used to maximise recall: one targets the device, one the screen.
DEFAULT_SCREEN_CLASSES = (
    "laptop screen",
    "cell phone screen",
    "cell phone",
    "smartphone",
    "smartphone screen",
    "tablet screen",
    "computer monitor",
    "television screen",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ModelSize(str, Enum):
    SMALL = "small"    # yolov8s-worldv2.pt
    MEDIUM = "medium"  # yolov8m-worldv2.pt
    LARGE = "large"    # yolov8l-worldv2.pt


_MODEL_WEIGHTS = {
    ModelSize.SMALL: "yolov8s-worldv2.pt",
    ModelSize.MEDIUM: "yolov8m-worldv2.pt",
    ModelSize.LARGE: "yolov8l-worldv2.pt",
}


@dataclass
class ScreenDetection:
    """A single detected screen region within a frame."""
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]          # (x1, y1, x2, y2) pixels
    bbox_coco: tuple[int, int, int, int]           # (x, y, w, h) pixels — COCO style
    bbox_yolo: tuple[float, float, float, float]   # (cx, cy, w, h) normalised 0–1 — YOLO style
    area_fraction: float                            # fraction of total frame area


@dataclass
class ScreenDetectionResult:
    """Detection output for one emitted frame.

    ``blur_score`` and ``novelty_score`` are computed on the *cropped screen
    region*, not the full frame, so they reflect content changes inside the
    detected screen rather than camera or background motion.
    """
    frame_index: int
    timestamp: float
    blur_score: float    # Laplacian variance of the screen crop
    novelty_score: float  # novelty score that triggered this emit
    detections: list[ScreenDetection]
    annotated_frame: Optional[np.ndarray] = None                    # populated when draw_boxes=True (default)
    cropped_screens: list[np.ndarray] = field(default_factory=list)  # one crop per detection, if crop_screens=True

    @property
    def has_detections(self) -> bool:
        return len(self.detections) > 0

    @property
    def largest_detection(self) -> Optional[ScreenDetection]:
        if not self.detections:
            return None
        return max(self.detections, key=lambda d: d.area_fraction)


# ---------------------------------------------------------------------------
# ScreenDetector
# ---------------------------------------------------------------------------

class ScreenDetector:
    """
    Detect laptop/phone/tablet screens in video frames using YOLO-World.

    YOLO-World supports open-vocabulary text prompts at inference time —
    no fine-tuning is required.  Requires ``pip install ultralytics``.

    Args:
        model_size: Pretrained weight size — ``"small"``, ``"medium"``, or
            ``"large"``.  Ignored when *weights_path* is provided.
        weights_path: Explicit path to a ``.pt`` weights file.  Overrides
            *model_size* when given.
        text_classes: Sequence of text prompts passed to YOLO-World as the
            detection vocabulary.
        confidence_threshold: Minimum detection confidence to keep.
        iou_threshold: IoU threshold for non-maximum suppression.
        draw_boxes: If ``True``, ``ScreenDetectionResult.annotated_frame``
            is populated with a copy of the frame annotated with bounding
            boxes.
        crop_screens: If ``True``, ``ScreenDetectionResult.cropped_screens``
            is populated with one crop per detection, in confidence order.
        box_color: BGR colour for drawn bounding boxes.
        box_thickness: Pixel thickness for drawn bounding boxes.
    """

    def __init__(
        self,
        model_size: str = "small",
        weights_path: Optional[Path] = None,
        text_classes: Sequence[str] = DEFAULT_SCREEN_CLASSES,
        confidence_threshold: float = 0.15,
        iou_threshold: float = 0.45,
        draw_boxes: bool = True,
        crop_screens: bool = False,
        box_color: tuple = (0, 255, 0),
        box_thickness: int = 2,
    ) -> None:
        self._model_size = ModelSize(model_size)
        self._weights_path = weights_path
        self._text_classes = tuple(text_classes)
        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._draw_boxes = draw_boxes
        self._crop_screens = crop_screens
        self._box_color = box_color
        self._box_thickness = box_thickness

        self._model = None  # loaded lazily

    # ------------------------------------------------------------------
    # Model loading (lazy)
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load the YOLO-World model.  Imports ultralytics lazily."""
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "Install ultralytics: pip install ultralytics"
            ) from e

        if self._weights_path is not None:
            weights = str(self._weights_path)
        else:
            weights = _MODEL_WEIGHTS[self._model_size]

        logger.debug("Loading YOLO-World weights: %s", weights)
        self._model = YOLO(weights)
        self._model.set_classes(list(self._text_classes))
        logger.debug(
            "Model loaded with %d text class(es): %s",
            len(self._text_classes),
            self._text_classes,
        )

    def _ensure_model(self) -> None:
        """Idempotent gate — load model only once."""
        if self._model is None:
            self._load_model()

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _run_inference(self, frame: np.ndarray) -> list[ScreenDetection]:
        """Run YOLO-World on *frame* and return sorted ScreenDetection list."""
        h, w = frame.shape[:2]
        frame_area = h * w

        results = self._model.predict(
            frame,
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            verbose=False,
        )

        detections: list[ScreenDetection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                cls_idx = int(box.cls[0])
                # Use the model's internal names list if available
                try:
                    class_name = result.names[cls_idx]
                except (KeyError, TypeError):
                    class_name = self._text_classes[cls_idx] if cls_idx < len(self._text_classes) else str(cls_idx)

                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = (
                    int(xyxy[0]), int(xyxy[1]),
                    int(xyxy[2]), int(xyxy[3]),
                )
                bw = max(0, x2 - x1)
                bh = max(0, y2 - y1)
                area_fraction = (bw * bh) / frame_area if frame_area > 0 else 0.0

                # COCO: (x, y, width, height) in pixels
                bbox_coco = (x1, y1, bw, bh)
                # YOLO: (cx, cy, w, h) normalised to [0, 1]
                bbox_yolo = (
                    (x1 + bw / 2) / w,
                    (y1 + bh / 2) / h,
                    bw / w,
                    bh / h,
                )

                detections.append(
                    ScreenDetection(
                        class_name=class_name,
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                        bbox_coco=bbox_coco,
                        bbox_yolo=bbox_yolo,
                        area_fraction=area_fraction,
                    )
                )

        # Sort by descending confidence
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _annotate(
        self, frame: np.ndarray, detections: list[ScreenDetection]
    ) -> np.ndarray:
        """Return an annotated copy of *frame* with bounding boxes drawn."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            cv2.rectangle(annotated, (x1, y1), (x2, y2), self._box_color, self._box_thickness)
            label = f"{det.class_name} {det.confidence:.0%}"
            # Draw label background
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                annotated,
                (x1, y1 - lh - baseline - 4),
                (x1 + lw, y1),
                self._box_color,
                -1,
            )
            cv2.putText(
                annotated, label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def _crop_largest_screen(
        self, frame: np.ndarray, detection: ScreenDetection
    ) -> np.ndarray:
        """Return a copy of the crop corresponding to *detection*."""
        x1, y1, x2, y2 = detection.bbox_xyxy
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        return frame[y1:y2, x1:x2].copy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_frame(self, result: FrameResult) -> ScreenDetectionResult:
        """
        Run detection on a single :class:`FrameResult`.

        Returns:
            :class:`ScreenDetectionResult` with detections and optional
            annotated/cropped images.
        """
        self._ensure_model()
        detections = self._run_inference(result.frame)

        annotated: Optional[np.ndarray] = None
        crops: list[np.ndarray] = []

        if self._draw_boxes:
            annotated = self._annotate(result.frame, detections)

        if self._crop_screens:
            crops = [self._crop_largest_screen(result.frame, d) for d in detections]

        logger.info(
            "Frame %07d  t=%.3fs  blur=%.1f  screens=%d",
            result.frame_index,
            result.timestamp,
            result.blur_score,
            len(detections),
        )

        return ScreenDetectionResult(
            frame_index=result.frame_index,
            timestamp=result.timestamp,
            blur_score=result.blur_score,
            novelty_score=result.novelty_score,
            detections=detections,
            annotated_frame=annotated,
            cropped_screens=crops,
        )

    def detect_frames(
        self,
        frame_results: Iterable[FrameResult],
    ) -> Generator[ScreenDetectionResult, None, None]:
        """Yield a :class:`ScreenDetectionResult` for each FrameResult in order."""
        for fr in frame_results:
            yield self.detect_frame(fr)

    def process_video(
        self,
        video_path: Union[str, Path],
        *,
        novelty_method: str = "orb",
        novelty_threshold: float = 0.05,
        window_size: int = 30,
        cooldown_frames: int = 2,
        skip_frames: int = 1,
    ) -> Generator[ScreenDetectionResult, None, None]:
        """
        Full crop-first pipeline: read every frame, run YOLO to find screens,
        crop the largest detection, then apply novelty detection and blur
        ranking on those crops.

        Frames with no YOLO detections are skipped entirely — novelty state is
        only updated when a screen is visible, so the similarity signal tracks
        changes in screen *content*, not background or camera motion.

        Args:
            video_path: Path to the input video file.
            novelty_method: ``"orb"``, ``"lpips"``, or ``"pixel"``.
            novelty_threshold: Emit a result when the crop-novelty score
                exceeds this value.  Lower = more frames emitted.
            window_size: Sliding window length (frames with detections) used
                to pick the sharpest crop at each emit.
            cooldown_frames: Minimum gap (in detected frames) between emits.
            skip_frames: Sample every Nth raw video frame (1 = every frame).

        Yields:
            :class:`ScreenDetectionResult` in temporal order.
        """
        self._ensure_model()

        # Build novelty detector
        method = NoveltyMethod(novelty_method)
        if method == NoveltyMethod.ORB:
            novelty_det = ORBNoveltyDetector()
        elif method == NoveltyMethod.LPIPS:
            novelty_det = LPIPSNoveltyDetector()
        else:
            novelty_det = PixelDiffNoveltyDetector()

        # Window stores: (frame_idx, timestamp, full_frame, crop, detections)
        window: deque[tuple] = deque(maxlen=window_size)
        frames_since_emit: int = cooldown_frames  # start ready to emit

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % skip_frames == 0:
                    # Step 1: YOLO on the full frame
                    detections = self._run_inference(frame)

                    if detections:
                        # Step 2: crop the largest detected screen
                        largest = max(detections, key=lambda d: d.area_fraction)
                        crop = self._crop_largest_screen(frame, largest)

                        # Step 3: novelty on crop
                        novelty = novelty_det.update(crop)
                        timestamp = frame_idx / fps

                        window.append((frame_idx, timestamp, frame, crop, detections))
                        frames_since_emit += 1

                        # Step 4: emit if novel enough and cooldown elapsed
                        if novelty >= novelty_threshold and frames_since_emit >= cooldown_frames:
                            # Pick the window entry with the sharpest crop
                            best = max(window, key=lambda e: BlurDetector.score(e[3]))
                            best_idx, best_ts, best_frame, best_crop, best_dets = best
                            blur_score = BlurDetector.score(best_crop)
                            frames_since_emit = 0

                            annotated: Optional[np.ndarray] = None
                            crops: list[np.ndarray] = []
                            if self._draw_boxes:
                                annotated = self._annotate(best_frame, best_dets)
                            if self._crop_screens:
                                crops = [
                                    self._crop_largest_screen(best_frame, d)
                                    for d in best_dets
                                ]

                            logger.info(
                                "Frame %07d  t=%.3fs  crop_blur=%.1f  novelty=%.3f  screens=%d",
                                best_idx, best_ts, blur_score, novelty, len(best_dets),
                            )

                            yield ScreenDetectionResult(
                                frame_index=best_idx,
                                timestamp=best_ts,
                                blur_score=blur_score,
                                novelty_score=novelty,
                                detections=best_dets,
                                annotated_frame=annotated,
                                cropped_screens=crops,
                            )

                frame_idx += 1
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def filter_frames_with_screens(
    detection_results: Iterable[ScreenDetectionResult],
    min_detections: int = 1,
    min_confidence: float = 0.0,
    min_area_fraction: float = 0.0,
) -> Generator[ScreenDetectionResult, None, None]:
    """
    Filter detection results to only those containing qualifying screens.

    Args:
        detection_results: Iterable of :class:`ScreenDetectionResult`.
        min_detections: Minimum number of detections required.
        min_confidence: All kept frames must have at least one detection
            above this confidence.
        min_area_fraction: All kept frames must have at least one detection
            above this area fraction.

    Yields:
        :class:`ScreenDetectionResult` instances that pass the filter.
    """
    for r in detection_results:
        qualifying = [
            d for d in r.detections
            if d.confidence >= min_confidence and d.area_fraction >= min_area_fraction
        ]
        if len(qualifying) >= min_detections:
            yield r


def detect_screens_in_video(
    video_path: Union[str, Path],
    *,
    # Novelty / window params (applied to screen crops)
    window_size: int = 30,
    novelty_method: str = "orb",
    novelty_threshold: float = 0.05,
    skip_frames: int = 1,
    # ScreenDetector params
    model_size: str = "small",
    weights_path: Optional[Path] = None,
    text_classes: Sequence[str] = DEFAULT_SCREEN_CLASSES,
    confidence_threshold: float = 0.15,
    iou_threshold: float = 0.45,
    draw_boxes: bool = True,
    crop_screens: bool = False,
    # Filter params
    screens_only: bool = False,
    min_area_fraction: float = 0.0,
) -> list[ScreenDetectionResult]:
    """
    End-to-end helper: detect screens in a video using the crop-first pipeline.

    YOLO runs on every raw frame first; novelty and blur are then computed on
    the cropped screen regions.  Internally uses
    :meth:`ScreenDetector.process_video`, optionally followed by
    :func:`filter_frames_with_screens`.

    Returns:
        List of :class:`ScreenDetectionResult` in temporal order.
    """
    detector = ScreenDetector(
        model_size=model_size,
        weights_path=weights_path,
        text_classes=text_classes,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        draw_boxes=draw_boxes,
        crop_screens=crop_screens,
    )

    detection_gen: Iterable[ScreenDetectionResult] = detector.process_video(
        video_path,
        novelty_method=novelty_method,
        novelty_threshold=novelty_threshold,
        window_size=window_size,
        skip_frames=skip_frames,
    )

    if screens_only:
        detection_gen = filter_frames_with_screens(
            detection_gen,
            min_area_fraction=min_area_fraction,
        )

    return list(detection_gen)


# ---------------------------------------------------------------------------
# CLI helpers (private)
# ---------------------------------------------------------------------------

def _save_images(
    results: list[ScreenDetectionResult],
    field_name: str,
    directory: Union[str, Path],
    ext: str = "jpg",
    quality: int = 95,
) -> None:
    """Save ``annotated_frame`` or ``cropped_screens`` fields to *directory*.

    For ``cropped_screens`` (a list), each crop is saved with a ``_N`` index
    suffix so multiple screens per frame don't collide.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == "jpg" else []

    saved = 0
    for r in results:
        value = getattr(r, field_name, None)
        if value is None:
            continue

        # cropped_screens is a list; annotated_frame is a single array
        imgs: list[tuple[np.ndarray, str]]
        if isinstance(value, list):
            imgs = [
                (img, f"frame_{r.frame_index:07d}_t{r.timestamp:.3f}s_{field_name}_{i}.{ext}")
                for i, img in enumerate(value)
                if img is not None
            ]
        else:
            imgs = [(value, f"frame_{r.frame_index:07d}_t{r.timestamp:.3f}s_{field_name}.{ext}")]

        for img, fname in imgs:
            cv2.imwrite(str(out_dir / fname), img, encode_params)
            saved += 1

    logger.info("Saved %d %s image(s) to %s", saved, field_name, out_dir)


def _write_json(results: list[ScreenDetectionResult], path: Union[str, Path]) -> None:
    """Serialise results to JSON, replacing np.ndarray fields with None."""
    def _sanitize(obj):
        if isinstance(obj, np.ndarray):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    raw = [asdict(r) for r in results]
    clean = _sanitize(raw)
    Path(path).write_text(json.dumps(clean, indent=2, ensure_ascii=False))


def _print_summary(results: list[ScreenDetectionResult]) -> None:
    """Print a tabular summary of detection results to stdout."""
    print(
        f"\n{'Frame':>8}  {'Time(s)':>8}  {'Blur':>8}  {'Screens':>7}  Detections"
    )
    print("-" * 70)
    for r in results:
        if r.detections:
            det_str = "  ".join(
                f"{d.class_name}({d.confidence:.0%})" for d in r.detections
            )
        else:
            det_str = "(none)"
        print(
            f"{r.frame_index:>8d}  {r.timestamp:>8.3f}  "
            f"{r.blur_score:>8.1f}  {len(r.detections):>7d}  {det_str}"
        )
    print(f"\nTotal frames: {len(results)}")
    frames_with = sum(1 for r in results if r.has_detections)
    print(f"Frames with screens: {frames_with}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> "argparse.ArgumentParser":
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Detect laptop/phone/tablet screens in a video (crop-first pipeline).\n\n"
            "YOLO-World runs on every frame first to locate screens; novelty detection\n"
            "(ORB / LPIPS / pixel-diff) and blur ranking then run on the cropped screen\n"
            "regions so that scene-change sensitivity reflects screen content only."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("video", help="Input video file path.")

    # Frame selection
    sel = p.add_argument_group("frame selection")
    sel.add_argument(
        "-m", "--method", default="orb", choices=["orb", "lpips", "pixel"],
        help="Novelty detection method.",
    )
    sel.add_argument(
        "-t", "--threshold", type=float, default=0.05,
        help=(
            "Novelty threshold applied to screen crops [0, 1].  "
            "Suggested ranges: ORB 0.03–0.10 | LPIPS 0.01–0.05 | pixel 0.005–0.02."
        ),
    )
    sel.add_argument(
        "-w", "--window-size", type=int, default=30,
        help="Sliding window size in frames.",
    )
    sel.add_argument(
        "-s", "--skip-frames", type=int, default=1,
        help="Analyse every Nth frame (1 = every frame).",
    )

    # Detection
    det = p.add_argument_group("detection")
    det.add_argument(
        "--model-size", default="small", choices=["small", "medium", "large"],
        help="YOLO-World model size.",
    )
    det.add_argument(
        "--weights", metavar="PATH",
        help="Explicit .pt weights file path (overrides --model-size).",
    )
    det.add_argument(
        "--classes", nargs="+", default=list(DEFAULT_SCREEN_CLASSES),
        metavar="CLASS",
        help="Text class prompts for YOLO-World.",
    )
    det.add_argument(
        "--confidence", type=float, default=0.15,
        help="Minimum detection confidence threshold.",
    )
    det.add_argument(
        "--iou", type=float, default=0.45,
        help="IoU threshold for non-maximum suppression.",
    )

    # Output
    out = p.add_argument_group("output")
    out.add_argument(
        "-o", "--output", metavar="FILE",
        help="Write results as JSON to this file (default: print summary to stdout).",
    )
    out.add_argument(
        "--screens-only", action="store_true",
        help="Only include frames where at least one screen was detected.",
    )
    out.add_argument(
        "--min-area", type=float, default=0.0, metavar="FRACTION",
        help="Minimum area fraction for a detection to count (0–1).",
    )
    out.add_argument(
        "--no-draw-boxes", dest="draw_boxes", action="store_false", default=True,
        help="Disable bounding-box annotation on output frames (on by default).",
    )
    out.add_argument(
        "--crop-screens", action="store_true",
        help="Crop every detected screen per frame (one image per detection).",
    )
    out.add_argument(
        "--save-crops", metavar="DIR",
        help="Save cropped screen images to this directory.",
    )
    out.add_argument(
        "--save-annotated", metavar="DIR",
        help="Save annotated frame images to this directory.",
    )
    out.add_argument(
        "--ext", default="jpg", choices=["jpg", "png"],
        help="Output image format for saved images.",
    )
    out.add_argument(
        "--jpg-quality", type=int, default=95,
        help="JPEG quality (1–100), ignored for PNG.",
    )

    p.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging.",
    )
    return p


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    # draw_boxes defaults True; --save-annotated also forces it on
    draw_boxes = args.draw_boxes or bool(args.save_annotated)
    # --crop-screens is implied when --save-crops is given
    crop_screens = args.crop_screens or bool(args.save_crops)

    results = detect_screens_in_video(
        video_path=args.video,
        window_size=args.window_size,
        novelty_method=args.method,
        novelty_threshold=args.threshold,
        skip_frames=args.skip_frames,
        model_size=args.model_size,
        weights_path=Path(args.weights) if args.weights else None,
        text_classes=args.classes,
        confidence_threshold=args.confidence,
        iou_threshold=args.iou,
        draw_boxes=draw_boxes,
        crop_screens=crop_screens,
        screens_only=args.screens_only,
        min_area_fraction=args.min_area,
    )

    if not results:
        print("No frames selected — try lowering --threshold.")
        return

    if args.save_annotated:
        _save_images(results, "annotated_frame", args.save_annotated, args.ext, args.jpg_quality)

    if args.save_crops:
        _save_images(results, "cropped_screens", args.save_crops, args.ext, args.jpg_quality)

    if args.output:
        _write_json(results, args.output)
        print(f"{len(results)} result(s) saved to {args.output}")
    else:
        _print_summary(results)


if __name__ == "__main__":
    main()
