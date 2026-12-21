# Semantic video retrieval — Stage 1

**Stage 2 draft:** see [STAGE2.md](STAGE2.md) for execution instructions. The current
`main.py index` defaults to multiscale indexing; use `baseline_main.py` for the frozen
Stage 1 commands below. Existing Stage 1 answers and measurements are unchanged.
The Stage 2 implementation and tests have not been executed.

CLIP ViT-B/32 indexes sampled video frames once. A separate process loads the saved
index and returns one strongest frame per natural-language query.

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
