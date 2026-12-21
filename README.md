# Semantic video retrieval — Stage 1

Assessment progress: Stage 1 baseline, Stage 2 multiscale experiment, and Stage 3
rejection experiment are implemented and recorded. See `NOTES.md`,
`stage2/RESEARCH_NOTES.md`, and `stage3/NOTES.md` for evidence and limitations.

CLIP ViT-B/32 indexes sampled video frames once. A separate process loads the saved
index and returns one strongest frame per natural-language query.

## Architecture through Stage 3

The indexer decodes each local video sequentially and samples at 0.5 second intervals.
Each timestamp is relative to the supplied clip. OpenCV converts frames from BGR to RGB;
the Transformers CLIP processor applies the model's resize, center crop, and normalization.
PyTorch runs the image encoder in inference mode and stores L2-normalized float32 vectors.
The compressed NPZ index contains embeddings, video filename, frame number, timestamp,
model identifier and resolved weight revision. Footage remains outside the repository.

At search time, each text query is encoded once with the same CLIP checkpoint. Exact
cosine search is a matrix-vector product across indexed frames. The highest scoring
frame supplies the video ID, timestamp, and score. Diagnostics retain the top five
frames; the public answer format emits one. The score ranks candidates and is not a
probability.

Stage 2 adds six image views for every sampled frame: the original global frame, a
square-padded global frame, and four overlapping padded tiles. Each view uses the same
CLIP weights. The frame score blends the original global similarity with the strongest
view similarity, then returns one result per original timestamp. This raised index cost
substantially and produced mixed retrieval changes; see the paired evidence in `stage2/`.

Stage 3 adds a scalar score threshold. Scores at or above the calibrated threshold keep
the `FOUND` answer; lower scores produce exactly `{ "id": ..., "status": "NOT_FOUND" }`.
The threshold was selected from a small four-query calibration subset. It rejected some
false matches but lost genuine matches and retained a false helmet match. This is a
measured negative result, not a reliable confidence estimator. Use `--no-rejection` to
reproduce Stage 2 answers. Stage 3 calibration and per-query outcomes are in `stage3/`.

## Checkpoint history

Stage 1 established CLIP ViT-B/32 frame retrieval, timestamped indexes, and measurements.
Stage 2 evaluated multi-scale crops for small objects and documented improvements and
regressions. Stage 3 tested no-match rejection on 20 queries and documented calibration
limits. Stage 4 temporal reasoning and optimization remain ahead.

## Setup

Python 3.13 recommended. Create and activate a virtual environment:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux/macOS use `python3 -m venv .venv` and `source .venv/bin/activate`.
The first run downloads pretrained weights. Set `HF_HOME` to a directory with at
least 1 GB free if workspace space is limited. CPU works; CUDA is selected when
supported by the installed PyTorch build.
For the complete tested dependency set, install `requirements-lock.txt` instead.
CPU inference uses four PyTorch intra-op threads.

## Required interface

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Video filename stems become video IDs. Queries are a JSON array of objects with
`id` and `text`. Answers preserve input order and IDs, with exactly one result per
query: `id`, `status`, `video_id`, `time_s`, and `score`.

`score` is cosine similarity between normalized image and text embeddings,
theoretically in [-1, 1]. It is not a calibrated probability. Stage 1 always returns
FOUND for the strongest frame; no rejection threshold has been calibrated.

Indexing writes `frames.npz` and `metrics.json`. Search only needs that directory
and the cached model: it never opens the videos. Query timing and top-five diagnostic
JSON files are written alongside the answers. Existing indexes are protected from
overwrite; select a new output directory to reindex.

## Reproduce the supplied checkpoint

```powershell
python main.py index --videos AI2SEE_Stage_1/videos --out index
python main.py search --index index --queries queries.json --out answers.json
python contact_sheet.py --videos AI2SEE_Stage_1/videos --queries queries.json --answers answers.json --out contact_sheet.jpg
python -m unittest -v
```

Defaults: `--interval 0.5`, `--batch-size 16`, `--device auto`.
Both main commands also accept `--device cpu` or `--device cuda`.

## Design

- Two frames per second improve coverage of brief actions compared with one frame
  per second at modest indexing cost: approximately 240 samples across two minutes.
  Events shorter than 0.5 seconds may still be missed. Sequential decoding preserves
  MP4-relative timestamps; source-dataset offsets are never used.
- Model: `openai/clip-vit-base-patch32`, with its matching Transformers processor.
  The resolved weight revision is stored in the index and reused for queries.
  There is no fine-tuning, query-specific logic, or hardcoded answer.
- Normalized float32 embeddings and frame metadata share a compressed NPZ file.
  NumPy exact dot-product search avoids approximate-search errors for this small archive.
- PyTorch evaluation/inference mode and image batches bound inference memory.
  All embeddings and metadata are retained in memory during indexing.
- Standard CLIP image preprocessing resizes, center-crops, and normalizes each frame.
- Index metrics separate model loading from decoding/encoding. Query timing follows
  a warmup and includes text processing, encoding, and exact ranking. Copying tensors
  to CPU synchronizes GPU work. File I/O and model/index loading are excluded.

## Verification and limitations

Tests check real synthetic-video decoding and timestamps, RGB conversion, cosine
ranking, invalid embeddings, duplicate suppression, and querying a persisted index
without videos. Visual inspection assesses semantic quality. See NOTES.md for results.

A single frame cannot establish event order or direction of motion. Small objects
may disappear during resizing or center cropping. Frame-index/FPS is a fallback
when decoder timestamps are unavailable and assumes constant frame rate. OpenCV can
report decoding failure as EOF; unexpectedly short coverage needs investigation.

Media, packet ZIPs, indexes, model weights, caches, and secrets are excluded from Git.
The requested derived contact sheet is included. Dataset attribution: CREDIT.txt.

## Sources and assistance

Written with OpenAI Codex. Encoding follows the CLIP paper and Transformers API;
the surrounding storage, sampling, CLI, and tests were authored for this assessment.
See AGENT_LOG.md for verification decisions.

- [CLIP paper](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)
- [Transformers CLIP documentation](https://huggingface.co/docs/transformers/model_doc/clip)
- [Hugging Face CLIP course](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/clip-and-relatives/clip)

Stage 3: search now applies a calibrated rejection threshold by default. Use --no-rejection to reproduce Stage 2. See stage3/NOTES.md for the measured negative result and limitations.

Stage 4: current search uses ordered before/after evidence and an in-process text-vector cache. See stage4/REPORT.md. Use --legacy for Stage 3 or --no-rejection for Stage 2. Final public answers are in answers.json.
