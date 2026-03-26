"""
vlm_transcriber.py — VLM-based text transcription for filtered video frames.

Takes FrameResult objects from blur_detection.VideoFrameAnalyzer, encodes each
frame as a base64 JPEG, and sends it to Claude (claude-opus-4-6) to transcribe
any visible text content.

Pipeline:
  1. blur_detection.VideoFrameAnalyzer yields novel, sharp FrameResult objects.
  2. VLMTranscriber encodes each frame and calls the Claude vision API.
  3. TranscriptionResult objects are returned/yielded in temporal order.

Typical use:
    results = transcribe_video("recording.mp4")
    for r in results:
        print(f"[{r.timestamp:.1f}s] {r.transcription}")
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Generator, Iterable, Optional, Union

import anthropic
import cv2
import numpy as np

from blur_detection import FrameResult, VideoFrameAnalyzer

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are a precise OCR and screen-content transcription assistant. "
    "When given a screenshot or video frame, transcribe all visible text "
    "faithfully, preserving structure (headings, lists, code blocks, tables, etc.). "
    "Output only the transcribed text — no commentary. "
    "If no text is visible, output an empty string."
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TranscriptionResult:
    """Transcription output paired with the metadata from its source frame."""
    frame_index: int      # index in the original video
    timestamp: float      # seconds from start
    blur_score: float     # Laplacian variance of the source frame
    novelty_score: float  # novelty score that triggered the emit
    transcription: str    # text extracted by the VLM (empty if none found)
    input_tokens: int     # API tokens consumed (input)
    output_tokens: int    # API tokens consumed (output)


# ---------------------------------------------------------------------------
# Transcriber
# ---------------------------------------------------------------------------

class VLMTranscriber:
    """
    Encodes video frames as base64 JPEGs and calls the Claude vision API
    to transcribe visible text.

    Args:
        model: Anthropic model ID to use.
        system_prompt: System instruction sent on every request.
        max_tokens: Maximum output tokens per transcription call.
        encode_quality: JPEG encoding quality [1–100] for frame compression.
        thinking: Whether to enable adaptive thinking.  Adds reasoning depth
            at the cost of extra tokens; useful for complex/noisy frames.
    """

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        system_prompt: str = _DEFAULT_SYSTEM,
        max_tokens: int = 4096,
        encode_quality: int = 90,
        thinking: bool = False,
    ) -> None:
        self._client = anthropic.Anthropic()
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.encode_quality = encode_quality
        self.thinking = thinking

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_frame(self, frame: np.ndarray) -> str:
        """Return a base64-encoded JPEG string for a BGR numpy frame."""
        ok, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.encode_quality]
        )
        if not ok:
            raise RuntimeError("cv2.imencode failed — cannot encode frame")
        return base64.standard_b64encode(buf.tobytes()).decode("utf-8")

    def _build_request(self, result: FrameResult, image_b64: str) -> dict:
        """Build the keyword-argument dict for client.messages.stream()."""
        req: dict = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            # Cache the system prompt — reduces cost when processing many frames
            system=[
                {
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Frame {result.frame_index} "
                                f"(t={result.timestamp:.3f}s). "
                                "Transcribe all visible text."
                            ),
                        },
                    ],
                }
            ],
        )
        if self.thinking:
            req["thinking"] = {"type": "adaptive"}
        return req

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe_frame(self, result: FrameResult) -> TranscriptionResult:
        """
        Send a single FrameResult to the VLM and return its transcription.

        Streaming is used so large outputs do not hit HTTP timeouts.
        """
        image_b64 = self._encode_frame(result.frame)
        request_kwargs = self._build_request(result, image_b64)

        with self._client.messages.stream(**request_kwargs) as stream:
            msg = stream.get_final_message()

        transcription = next(
            (b.text for b in msg.content if b.type == "text"), ""
        ).strip()
        usage = msg.usage

        logger.info(
            "Frame %07d  t=%.3fs  blur=%.1f  tokens(in=%d out=%d)  chars=%d",
            result.frame_index,
            result.timestamp,
            result.blur_score,
            usage.input_tokens,
            usage.output_tokens,
            len(transcription),
        )

        return TranscriptionResult(
            frame_index=result.frame_index,
            timestamp=result.timestamp,
            blur_score=result.blur_score,
            novelty_score=result.novelty_score,
            transcription=transcription,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

    def transcribe_frames(
        self,
        frame_results: Iterable[FrameResult],
    ) -> Generator[TranscriptionResult, None, None]:
        """Yield a TranscriptionResult for each FrameResult in order."""
        for fr in frame_results:
            yield self.transcribe_frame(fr)


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def transcribe_video(
    video_path: Union[str, Path],
    *,
    window_size: int = 30,
    novelty_method: str = "orb",
    novelty_threshold: float = 0.4,
    skip_frames: int = 1,
    model: str = "claude-opus-4-6",
    system_prompt: str = _DEFAULT_SYSTEM,
    max_tokens: int = 4096,
    thinking: bool = False,
) -> list[TranscriptionResult]:
    """
    End-to-end helper: extract novel frames from a video and transcribe them.

    Internally chains VideoFrameAnalyzer → VLMTranscriber.

    Returns:
        List of TranscriptionResult in temporal order.
    """
    analyzer = VideoFrameAnalyzer(
        window_size=window_size,
        novelty_method=novelty_method,
        novelty_threshold=novelty_threshold,
    )
    transcriber = VLMTranscriber(
        model=model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        thinking=thinking,
    )

    results: list[TranscriptionResult] = []
    for tr in transcriber.transcribe_frames(
        analyzer.process_video(video_path, skip_frames=skip_frames)
    ):
        results.append(tr)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> "argparse.ArgumentParser":
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Extract novel frames from a screen-recording video and transcribe\n"
            "their text using Claude.\n\n"
            "Frame selection uses blur_detection (ORB / LPIPS / pixel-diff novelty\n"
            "+ Laplacian sharpness ranking). Transcription uses the Claude vision API."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input
    p.add_argument("video", help="Input video file path.")

    # Output
    p.add_argument(
        "-o", "--output",
        help="Write results as JSON to this file (default: print to stdout).",
    )

    # Frame selection (blur_detection)
    sel = p.add_argument_group("frame selection")
    sel.add_argument(
        "-m", "--method", default="orb", choices=["orb", "lpips", "pixel"],
        help="Novelty detection method.",
    )
    sel.add_argument(
        "-t", "--threshold", type=float, default=0.4,
        help=(
            "Novelty threshold [0, 1].  Suggested ranges: "
            "ORB 0.3–0.5 | LPIPS 0.05–0.15 | pixel 0.02–0.08."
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

    # VLM options
    vlm = p.add_argument_group("VLM / transcription")
    vlm.add_argument(
        "--model", default="claude-opus-4-6",
        help="Anthropic model ID.",
    )
    vlm.add_argument(
        "--max-tokens", type=int, default=4096,
        help="Maximum output tokens per frame.",
    )
    vlm.add_argument(
        "--system-prompt", default=_DEFAULT_SYSTEM,
        help="System prompt sent to the VLM.",
    )
    vlm.add_argument(
        "--thinking", action="store_true",
        help="Enable adaptive thinking (deeper reasoning, higher token cost).",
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

    results = transcribe_video(
        video_path=args.video,
        window_size=args.window_size,
        novelty_method=args.method,
        novelty_threshold=args.threshold,
        skip_frames=args.skip_frames,
        model=args.model,
        system_prompt=args.system_prompt,
        max_tokens=args.max_tokens,
        thinking=args.thinking,
    )

    if not results:
        print("No novel frames detected — try lowering --threshold.")
        return

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(
            json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False)
        )
        print(f"{len(results)} transcription(s) saved to {args.output}")
    else:
        for r in results:
            print(f"\n--- Frame {r.frame_index}  t={r.timestamp:.3f}s "
                  f"blur={r.blur_score:.1f} ---")
            print(r.transcription if r.transcription else "(no text found)")

    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    print(
        f"\nFrames processed: {len(results)} | "
        f"Tokens — input: {total_in}  output: {total_out}"
    )


if __name__ == "__main__":
    main()
