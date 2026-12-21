# Stage 1 results

## Reproducibility and measured performance

- Model/weights: `openai/clip-vit-base-patch32`, revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Python 3.13; PyTorch 2.11.0+cpu; Transformers 5.3.0; Windows x64.
  CPU inference with four intra-op threads. The available RTX 4050 was not used
  because this runtime has a CPU PyTorch build. See requirements-lock.txt for installed versions.
- Supplied videos: 30 fps, 1,800 frames each, 60 seconds each.
  Sequential decoding reads 3,600 source frames; CLIP processes 240 sampled frames
  (120 per video), at 0.5-second intervals from 0 through 59.5 seconds.
- Saved embedding index: **459,469 bytes** (about 449 KiB), excluding weights and metric JSON.
- End-to-end indexing: **101.207 s**. Model loading/download was **59.636 s**;
  decoding and image encoding were **41.459 s**. The remainder includes saving and report work.
- Five warm query latencies: **25.05, 25.26, 14.45, 18.80, 29.42 ms**.
  Median **25.05 ms**; descriptive p95 **28.59 ms**. This is only five queries, not a
  stable production tail-latency estimate. Loading the model/index and output I/O are excluded.
- Search ran in a new process with `HF_HUB_OFFLINE=1`, using only the saved index and
  cached weights. The original videos are not accessed by the search implementation.

Raw measurements: index_metrics.json and answers.metrics.json.

## Visual review

The contact sheet shows the untouched strongest-frame outputs from answers.json.

| Query | Result | Inspection |
|---|---|---|
| Q01 | V1, 47.0 s | Indoor waiting area with multiple rows of benches visible. |
| Q02 | V2, 18.5 s | Large white bus visible in the foreground parking lot. |
| Q03 | V2, 35.5 s | Cyclist visibly riding between parked vehicles. |
| Q04 | V1, 8.5 s | Person seated on the pink/red bench beside the windows. |
| Q05 | V2, 19.0 s | Failure: bus still dominates the foreground; requested later pedestrian event is not shown. |

Four results visually match the requested scene or action; Q05 fails. This is a
manual check on five supplied queries, not an independent accuracy benchmark.
Motion direction and event order require neighboring frames, not just the contact sheet.

## Weak result: temporal language attracts the excluded object

Hypothesis: Q05's words “bus” and “bicycle” influence CLIP's global similarity more
strongly than the absence/order relation “after ... are gone.” In addition, the model
scores independent images and has no sequence representation to establish “after.”

Test: keep the index fixed and compare three prompts using the same search command.

| Prompt variant | Strongest frame | Cosine score |
|---|---|---|
| Original Q05 | V2, 19.0 s | 0.2220 |
| Remove “after the bus and bicycle are gone” | V2, 56.5 s | 0.2032 |
| Replace that clause with “while a bus is present” | V2, 19.0 s | 0.2420 |

The shorter prompt retrieves a visible foreground pedestrian. The original and
bus-present prompts select exactly the same bus frame. This supports noun-dominated
matching in this example; it does not prove a universal explanation. Scores across
different prompts should not be interpreted as calibrated confidence comparisons.
The experiment's inputs, outputs, diagnostics, and contact sheet are in experiments/.

```powershell
python main.py search --index index --queries experiments/prompt_ablation_queries.json --out experiments/prompt_ablation_answers.json
```

No prompt rewriting or manual correction was applied to the submitted answers.
A testable later improvement is to retrieve the requested event and verify ordering
against separately localized prerequisite events. Evaluate it on held-out order-reversed
queries to distinguish actual temporal reasoning from a preference for late timestamps.

## Verification

Four automated tests passed: cosine ranking/suppression, invalid-vector handling,
real synthetic-video decoding with exact sampled timestamps and RGB conversion, and
the required output contract when searching a persisted index without source videos.
The two required commands were also executed on the actual supplied inputs in separate
processes. All five query IDs appear exactly once, scores are finite, timestamps lie
inside their clips, and the generated contact sheet was visually inspected.
