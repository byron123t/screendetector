"""
blur_detection.py — Video frame novelty detection and blur ranking module.

Pipeline:
  1. For each frame, compute a novelty score vs. the previous frame
     using ORB feature matching or LPIPS perceptual similarity.
  2. When novelty exceeds a threshold (new screen content detected),
     pick the sharpest (least blurry) frame from the sliding window
     of the last N frames and yield it.

Intended use: screen recordings of phones/laptops fed into a VLM.
Selecting one sharp, novel frame per "scene" saves tokens and processing.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Generator, Iterator, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class NoveltyMethod(str, Enum):
    ORB = "orb"
    LPIPS = "lpips"
    PIXEL = "pixel"  # fast fallback — mean absolute pixel difference


@dataclass
class FrameResult:
    """A selected frame emitted by :class:`VideoFrameAnalyzer`."""
    frame_index: int        # index in the original video
    timestamp: float        # seconds from start
    frame: np.ndarray       # BGR image (H×W×3)
    blur_score: float       # Laplacian variance — higher is sharper
    novelty_score: float    # score that triggered the emit [0, 1]


# ---------------------------------------------------------------------------
# Blur scoring
# ---------------------------------------------------------------------------

class BlurDetector:
    """Measure image sharpness via Laplacian variance."""

    @staticmethod
    def score(frame: np.ndarray) -> float:
        """Return sharpness score.  Higher → sharper."""
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame
        )
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def is_blurry(frame: np.ndarray, threshold: float = 100.0) -> bool:
        return BlurDetector.score(frame) < threshold


# ---------------------------------------------------------------------------
# Novelty detectors
# ---------------------------------------------------------------------------

class ORBNoveltyDetector:
    """
    Novelty via ORB feature matching.

    Novelty score = 1 − clamp(good_match_ratio / match_ratio_threshold, 0, 1)

    A low ratio of matching keypoints between consecutive frames indicates
    that the screen content has significantly changed.

    Args:
        match_ratio_threshold: Fraction of keypoints that must match for the
            frames to be considered *similar*.  Higher → more sensitive
            (requires more matches to call a frame "not novel").
        min_keypoints: Frames with fewer keypoints than this are treated as
            novel regardless (e.g. blank / transitioning screens).
        hamming_threshold: Maximum Hamming distance for a match to be "good".
        resize: Downscale the longest edge to this before ORB detection.
            Dramatically reduces CPU cost with negligible accuracy loss.
    """

    def __init__(
        self,
        match_ratio_threshold: float = 0.6,
        min_keypoints: int = 10,
        hamming_threshold: int = 64,
        n_features: int = 200,
        resize: int = 640,
    ) -> None:
        self._orb = cv2.ORB_create(nfeatures=n_features)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._threshold = match_ratio_threshold
        self._min_kp = min_keypoints
        self._hamming = hamming_threshold
        self._resize = resize
        self._prev_descs: Optional[np.ndarray] = None

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        scale = self._resize / max(h, w)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return gray

    def update(self, frame: np.ndarray) -> float:
        """Return novelty score [0, 1].  Call once per frame in order."""
        gray = self._prepare(frame)
        _, descs = self._orb.detectAndCompute(gray, None)

        if self._prev_descs is None or descs is None or len(descs) < self._min_kp:
            self._prev_descs = descs
            return 1.0

        if len(self._prev_descs) < self._min_kp:
            self._prev_descs = descs
            return 1.0

        matches = self._bf.match(self._prev_descs, descs)
        good = [m for m in matches if m.distance < self._hamming]
        ratio = len(good) / max(len(descs), len(self._prev_descs))
        novelty = 1.0 - min(ratio / self._threshold, 1.0)

        self._prev_descs = descs
        return novelty

    def reset(self) -> None:
        self._prev_descs = None


class LPIPSNoveltyDetector:
    """
    Novelty via LPIPS perceptual similarity (requires ``pip install lpips``).

    LPIPS distance is naturally in [0, 1] for typical images; we clip it
    there and use it directly as the novelty score.

    Args:
        net: Backbone network — ``"alex"`` (fast) or ``"vgg"`` (accurate).
        resize: Frames are resized to this square before computing LPIPS
            to keep GPU/CPU load predictable.
    """

    def __init__(self, net: str = "alex", resize: int = 256) -> None:
        try:
            import lpips
            import torch
        except ImportError as e:
            raise ImportError(
                "Install lpips and torch: pip install lpips torch"
            ) from e

        self._lpips = lpips.LPIPS(net=net, verbose=False)
        self._torch = torch
        self._resize = resize
        self._prev: Optional[object] = None  # torch.Tensor

    def _to_tensor(self, frame: np.ndarray):
        rgb = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.ndim == 3
            else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        )
        rgb = cv2.resize(rgb, (self._resize, self._resize))
        t = (
            self._torch.from_numpy(rgb)
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 127.5
            - 1.0
        )
        return t

    def update(self, frame: np.ndarray) -> float:
        """Return novelty score [0, 1].  Call once per frame in order."""
        tensor = self._to_tensor(frame)

        if self._prev is None:
            self._prev = tensor
            return 1.0

        with self._torch.no_grad():
            dist = float(self._lpips(self._prev, tensor).item())

        self._prev = tensor
        return min(max(dist, 0.0), 1.0)

    def reset(self) -> None:
        self._prev = None


class PixelDiffNoveltyDetector:
    """
    Novelty via 95th-percentile absolute pixel difference on a downscaled frame.

    Using the 95th percentile (instead of the mean) makes this sensitive to
    small but significant localized changes — a new popup, a line of text
    appearing, a cursor moving — without being skewed by bulk static regions.

    Args:
        scale: Downscale the longest edge to this before comparing (speed).
        percentile: Pixel-diff percentile used as the novelty signal.
            95 is a good default; lower values approach mean behaviour.
    """

    def __init__(self, scale: int = 256, percentile: float = 95.0) -> None:
        self._scale = scale
        self._percentile = percentile
        self._prev: Optional[np.ndarray] = None

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        scale = self._scale / max(h, w)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return gray

    def update(self, frame: np.ndarray) -> float:
        """Return novelty score [0, 1].  Call once per frame in order."""
        curr = self._prepare(frame).astype(np.float32)

        if self._prev is None:
            self._prev = curr
            return 1.0

        abs_diff = np.abs(curr - self._prev)
        novelty = float(np.percentile(abs_diff, self._percentile)) / 255.0
        self._prev = curr
        return novelty

    def reset(self) -> None:
        self._prev = None


# ---------------------------------------------------------------------------
# Sliding-window type alias
# ---------------------------------------------------------------------------

_WindowEntry = tuple[int, float, np.ndarray]  # (idx, ts, frame) — blur scored lazily at emit


# ---------------------------------------------------------------------------
# Main analyzer
# ---------------------------------------------------------------------------

class VideoFrameAnalyzer:
    """
    Detect novel screen content in a video and surface the sharpest frame
    from the surrounding sliding window.

    Args:
        window_size: Number of frames in the sliding window (30 or 60 are
            good choices for typical screen recordings).
        novelty_method: Which detector to use — ``"orb"``, ``"lpips"``, or
            ``"pixel"``.
        novelty_threshold: Score in [0, 1] above which a frame is considered
            novel.  Tune this per recording; 0.1–0.25 works well for ORB,
            0.03–0.10 for LPIPS, 0.01–0.05 for pixel diff.
        cooldown_frames: Minimum gap between two emitted results.  Prevents
            rapid burst emission during animated transitions.
        orb_match_ratio_threshold: Passed to :class:`ORBNoveltyDetector`.
            Higher → more sensitive (harder to be called "not novel").
        lpips_net: Backbone for LPIPS (``"alex"`` or ``"vgg"``).
    """

    def __init__(
        self,
        window_size: int = 30,
        novelty_method: Union[NoveltyMethod, str] = NoveltyMethod.ORB,
        novelty_threshold: float = 0.15,
        cooldown_frames: int = 2,
        orb_match_ratio_threshold: float = 0.6,
        lpips_net: str = "alex",
    ) -> None:
        self.window_size = window_size
        self.novelty_threshold = novelty_threshold
        self.cooldown_frames = cooldown_frames

        method = NoveltyMethod(novelty_method)
        if method == NoveltyMethod.ORB:
            self._novelty = ORBNoveltyDetector(
                match_ratio_threshold=orb_match_ratio_threshold
            )
        elif method == NoveltyMethod.LPIPS:
            self._novelty = LPIPSNoveltyDetector(net=lpips_net)
        elif method == NoveltyMethod.PIXEL:
            self._novelty = PixelDiffNoveltyDetector()
        else:
            raise ValueError(f"Unknown novelty method: {novelty_method}")

        self._window: deque[_WindowEntry] = deque(maxlen=window_size)
        self._frames_since_emit: int = cooldown_frames  # start ready

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _best_in_window(self) -> Optional[tuple[int, float, np.ndarray, float]]:
        """Score blur only now, only for the window frames."""
        if not self._window:
            return None
        scored = ((idx, ts, f, BlurDetector.score(f)) for idx, ts, f in self._window)
        return max(scored, key=lambda e: e[3])

    def _reset_state(self) -> None:
        self._novelty.reset()
        self._window.clear()
        self._frames_since_emit = self.cooldown_frames

    def _process_frame(
        self, frame: np.ndarray, frame_idx: int, timestamp: float
    ) -> Optional[FrameResult]:
        novelty = self._novelty.update(frame)

        self._window.append((frame_idx, timestamp, frame))
        self._frames_since_emit += 1

        if (
            novelty >= self.novelty_threshold
            and self._frames_since_emit >= self.cooldown_frames
        ):
            best = self._best_in_window()
            if best is not None:
                idx, ts, best_frame, best_blur = best
                self._frames_since_emit = 0
                return FrameResult(
                    frame_index=idx,
                    timestamp=ts,
                    frame=best_frame,
                    blur_score=best_blur,
                    novelty_score=novelty,
                )
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: Union[str, Path],
        skip_frames: int = 1,
    ) -> Generator[FrameResult, None, None]:
        """
        Process a video file and yield one :class:`FrameResult` per detected
        scene change, containing the sharpest frame from the sliding window.

        Args:
            video_path: Path to the video file (any format OpenCV supports).
            skip_frames: Analyse every Nth frame.  ``1`` = every frame,
                ``2`` = every other frame, etc.  Useful to trade recall for
                speed on high-fps recordings.

        Yields:
            :class:`FrameResult` instances in temporal order.
        """
        self._reset_state()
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
                    result = self._process_frame(frame, frame_idx, frame_idx / fps)
                    if result is not None:
                        yield result

                frame_idx += 1
        finally:
            cap.release()

    def process_frames(
        self,
        frames: Iterator[np.ndarray],
        fps: float = 30.0,
    ) -> Generator[FrameResult, None, None]:
        """
        Process an iterable of BGR frames (e.g. from a webcam, screenshot
        stream, or pre-loaded list) and yield :class:`FrameResult` instances.

        Args:
            frames: Iterable of BGR ``np.ndarray`` images.
            fps: Frames per second used to compute timestamps.

        Yields:
            :class:`FrameResult` instances in temporal order.
        """
        self._reset_state()
        for frame_idx, frame in enumerate(frames):
            result = self._process_frame(frame, frame_idx, frame_idx / fps)
            if result is not None:
                yield result


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def extract_novel_frames(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    window_size: int = 30,
    novelty_method: str = "orb",
    novelty_threshold: float = 0.15,
    skip_frames: int = 1,
    image_ext: str = "jpg",
    jpg_quality: int = 95,
) -> list[Path]:
    """
    High-level helper: extract novel, sharp frames from a video to disk.

    Returns:
        List of saved image paths in temporal order.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analyzer = VideoFrameAnalyzer(
        window_size=window_size,
        novelty_method=novelty_method,
        novelty_threshold=novelty_threshold,
    )

    saved: list[Path] = []
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpg_quality] if image_ext == "jpg" else []

    for result in analyzer.process_video(video_path, skip_frames=skip_frames):
        fname = (
            f"frame_{result.frame_index:07d}"
            f"_t{result.timestamp:.3f}s"
            f"_blur{result.blur_score:.1f}"
            f".{image_ext}"
        )
        out_path = output_dir / fname
        cv2.imwrite(str(out_path), result.frame, encode_params)
        saved.append(out_path)
        logger.info(
            "Saved %s  (novelty=%.3f  blur=%.1f)",
            out_path.name,
            result.novelty_score,
            result.blur_score,
        )

    return saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> "argparse.ArgumentParser":
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Extract novel, sharp frames from a screen-recording video.\n"
            "Frames are selected by detecting scene changes via ORB / LPIPS / pixel diff,\n"
            "then picking the least blurry frame from the sliding window around each change."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", help="Input video file path.")
    p.add_argument(
        "-o", "--output-dir", default="output_frames",
        help="Directory to save extracted frames.",
    )
    p.add_argument(
        "-w", "--window-size", type=int, default=30, choices=[30, 60],
        help="Sliding window size in frames.",
    )
    p.add_argument(
        "-m", "--method", default="orb", choices=["orb", "lpips", "pixel"],
        help="Novelty detection method.",
    )
    p.add_argument(
        "-t", "--threshold", type=float, default=0.15,
        help=(
            "Novelty threshold [0, 1].  Suggested ranges: "
            "ORB 0.10–0.25 | LPIPS 0.03–0.10 | pixel 0.01–0.05."
        ),
    )
    p.add_argument(
        "-s", "--skip-frames", type=int, default=1,
        help="Analyse every Nth frame (1 = every frame).",
    )
    p.add_argument(
        "--ext", default="jpg", choices=["jpg", "png"],
        help="Output image format.",
    )
    p.add_argument(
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

    saved = extract_novel_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        window_size=args.window_size,
        novelty_method=args.method,
        novelty_threshold=args.threshold,
        skip_frames=args.skip_frames,
        image_ext=args.ext,
        jpg_quality=args.jpg_quality,
    )

    print(f"\n{len(saved)} frame(s) saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
