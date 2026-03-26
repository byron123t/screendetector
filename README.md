# Video Frame Analysis Pipeline

Three-stage pipeline for extracting and analysing screen content from video recordings.

```
blur_detection.py  →  screen_detector.py  →  vlm_transcriber.py
  (frame selection)     (screen detection)      (text transcription)
```

Each stage can be used standalone or chained programmatically.

---

## Modules

### `blur_detection.py` — Novel frame extraction

Reads a video and emits one sharp, representative frame per scene change. Uses a sliding window to buffer recent frames, scores them by Laplacian sharpness, and yields the sharpest frame whenever novelty exceeds a threshold.

**Novelty methods:**

| Method | How it works | Speed | Best for |
|---|---|---|---|
| `orb` (default) | ORB feature-match ratio | Fast | General screen recordings |
| `pixel` | 95th-percentile pixel diff | Fastest | Static-camera recordings |
| `lpips` | Perceptual similarity (LPIPS) | Slow | High-quality similarity |

```bash
python blur_detection.py video.mp4 -o output_frames/
python blur_detection.py video.mp4 -m pixel -t 0.03 -w 60
```

```python
from blur_detection import VideoFrameAnalyzer

analyzer = VideoFrameAnalyzer(novelty_method="orb", novelty_threshold=0.15)
for frame_result in analyzer.process_video("video.mp4"):
    print(f"[{frame_result.timestamp:.1f}s] blur={frame_result.blur_score:.1f}")
```

---

### `screen_detector.py` — Screen detection (YOLO-World)

Detects laptop/phone/tablet screens in video frames using [YOLO-World](https://docs.ultralytics.com/models/yolo-world/), an open-vocabulary detector driven by text prompts — no fine-tuning required.

**Pipeline order (crop-first):**
1. YOLO-World runs on every raw video frame to locate screen regions
2. Frames with no detections are skipped
3. The largest detected screen is cropped
4. Novelty detection (ORB/LPIPS/pixel) and blur scoring run **on the crop**, so scene-change sensitivity reflects changes in screen content rather than camera motion or background
5. The sliding window picks the sharpest crop at each emit

Each detected screen in an emitted frame is cropped into a separate image when `--crop-screens` is set.

**Bounding box formats** — every `ScreenDetection` carries three formats:
- `bbox_xyxy` — `(x1, y1, x2, y2)` pixel coordinates
- `bbox_coco` — `(x, y, w, h)` pixel coordinates (COCO style)
- `bbox_yolo` — `(cx, cy, w, h)` normalised to `[0, 1]` (YOLO style)

```bash
# Detect screens, print summary
python screen_detector.py video.mp4 -v --screens-only

# Save annotated frames and per-screen crops
python screen_detector.py video.mp4 --save-annotated ./annotated/ --save-crops ./crops/

# Write JSON output
python screen_detector.py video.mp4 --screens-only -o results.json

# Custom class prompts, larger model
python screen_detector.py video.mp4 --classes "laptop" "monitor" --model-size medium

# Tune sensitivity (lower threshold = more frames emitted)
python screen_detector.py video.mp4 -t 0.03 --confidence 0.10
```

```python
from screen_detector import ScreenDetector, detect_screens_in_video

# High-level helper
results = detect_screens_in_video("video.mp4", screens_only=True, crop_screens=True)
for r in results:
    print(f"[{r.timestamp:.1f}s] {len(r.detections)} screen(s), blur={r.blur_score:.1f}")
    for i, det in enumerate(r.detections):
        print(f"  [{i}] {det.class_name} {det.confidence:.0%}  yolo={det.bbox_yolo}")

# Lower-level: run YOLO on pre-selected FrameResult objects
detector = ScreenDetector(confidence_threshold=0.15, draw_boxes=True)
for screen_result in detector.process_video("video.mp4", novelty_threshold=0.05):
    ...
```

**Default detection classes:**
```python
"laptop screen", "cell phone screen", "cell phone",
"smartphone", "smartphone screen", "tablet screen",
"computer monitor", "television screen"
```

> **Note on phone detection:** YOLO-World's CLIP embeddings align best with `"cell phone"` and `"cell phone screen"` (COCO vocabulary). `"smartphone"` / `"smartphone screen"` are included as supplementary prompts.

---

### `vlm_transcriber.py` — Text transcription (Claude)

Encodes novel frames as base64 JPEGs and calls the Claude vision API to transcribe all visible text, preserving structure (headings, lists, code blocks, tables).

```bash
python vlm_transcriber.py video.mp4
python vlm_transcriber.py video.mp4 -o transcriptions.json
python vlm_transcriber.py video.mp4 --model claude-opus-4-6 --thinking
```

```python
from vlm_transcriber import transcribe_video

results = transcribe_video("video.mp4", novelty_threshold=0.4)
for r in results:
    print(f"[{r.timestamp:.1f}s] {r.transcription}")
```

Requires `ANTHROPIC_API_KEY` in the environment.

---

## Installation

```bash
pip install -r requirements.txt

# For LPIPS novelty method:
pip install lpips torch

# For screen detection:
pip install ultralytics
```

**`requirements.txt`:**
```
anthropic>=0.40
opencv-python>=4.8
numpy>=1.24
# lpips>=0.1.4  (optional)
# torch>=2.0    (optional)
# ultralytics>=8.1  (optional, screen_detector.py only)
```

---

## CLI Reference

### `blur_detection.py`

| Flag | Default | Description |
|---|---|---|
| `video` | — | Input video path |
| `-o / --output-dir` | `output_frames` | Directory for saved frames |
| `-m / --method` | `orb` | Novelty method: `orb`, `lpips`, `pixel` |
| `-t / --threshold` | `0.15` | Novelty threshold `[0, 1]` |
| `-w / --window-size` | `30` | Sliding window size (frames) |
| `-s / --skip-frames` | `1` | Analyse every Nth frame |
| `--ext` | `jpg` | Output format: `jpg`, `png` |
| `--jpg-quality` | `95` | JPEG quality |
| `-v / --verbose` | — | Debug logging |

### `screen_detector.py`

**Frame selection:**

| Flag | Default | Description |
|---|---|---|
| `-m / --method` | `orb` | Novelty method (applied to crops) |
| `-t / --threshold` | `0.05` | Novelty threshold — lower = more frames |
| `-w / --window-size` | `30` | Sliding window size |
| `-s / --skip-frames` | `1` | Analyse every Nth frame |

**Detection:**

| Flag | Default | Description |
|---|---|---|
| `--model-size` | `small` | YOLO-World size: `small`, `medium`, `large` |
| `--weights` | — | Explicit `.pt` path (overrides `--model-size`) |
| `--classes` | *(see above)* | Text prompts for YOLO-World |
| `--confidence` | `0.15` | Minimum detection confidence |
| `--iou` | `0.45` | NMS IoU threshold |

**Output:**

| Flag | Default | Description |
|---|---|---|
| `-o / --output` | — | Write JSON to file |
| `--screens-only` | — | Only emit frames with detections |
| `--min-area` | `0.0` | Minimum detection area fraction |
| `--no-draw-boxes` | — | Disable bounding-box annotation (on by default) |
| `--crop-screens` | — | Save one crop per detected screen |
| `--save-annotated DIR` | — | Write annotated frames to directory |
| `--save-crops DIR` | — | Write screen crops to directory |
| `--ext` | `jpg` | Image format: `jpg`, `png` |
| `--jpg-quality` | `95` | JPEG quality |

### `vlm_transcriber.py`

| Flag | Default | Description |
|---|---|---|
| `video` | — | Input video path |
| `-o / --output` | — | Write JSON to file |
| `-m / --method` | `orb` | Novelty method |
| `-t / --threshold` | `0.4` | Novelty threshold |
| `-w / --window-size` | `30` | Sliding window size |
| `-s / --skip-frames` | `1` | Analyse every Nth frame |
| `--model` | `claude-opus-4-6` | Anthropic model ID |
| `--max-tokens` | `4096` | Max output tokens per frame |
| `--thinking` | — | Enable adaptive thinking |

---

## Output formats

### JSON (`-o results.json`)

`screen_detector.py` and `vlm_transcriber.py` both write JSON arrays. Image fields (`annotated_frame`, `cropped_screens`) are serialised as `null`.

```json
[
  {
    "frame_index": 42,
    "timestamp": 1.4,
    "blur_score": 312.5,
    "novelty_score": 0.21,
    "detections": [
      {
        "class_name": "laptop screen",
        "confidence": 0.81,
        "bbox_xyxy": [120, 45, 890, 620],
        "bbox_coco": [120, 45, 770, 575],
        "bbox_yolo": [0.502, 0.494, 0.601, 0.896],
        "area_fraction": 0.538
      }
    ],
    "annotated_frame": null,
    "cropped_screens": null
  }
]
```

### Saved images

Annotated frames: `frame_0000042_t1.400s_annotated_frame.jpg`

Screen crops (one per detection): `frame_0000042_t1.400s_cropped_screens_0.jpg`, `_1.jpg`, …
