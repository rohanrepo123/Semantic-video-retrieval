# Stage 4: temporal retrieval and repeated-search optimization

## Approach

The new search decomposes simple before/after clauses into a requested event and a reference event. It scores both descriptions across the existing six-view CLIP index and selects an ordered pair within one video. The returned timestamp belongs to the requested event. The pair score is 70% target evidence and 30% reference evidence. Prefix/suffix best-score scans enforce strict frame order. Query IDs and clip-specific timestamps are not used. Both leading 'After B, show A' and trailing 'A before/after B' forms are supported.

This is an event-order heuristic, not a trained video model. It cannot establish identity continuity, motion direction, negation, or pronoun references. The reference event's strongest frame is not necessarily its first occurrence. Other sentence structures fall back to frame retrieval. Stage 3's unchanged threshold is applied to the new score, which is not recalibrated for temporal pairs; this causes observable false rejections.

## Controlled optimization

The bottleneck tested was repeated CLIP text encoding. The baseline re-encodes every clause on every call. The optimized engine caches normalized text vectors by exact clause text for its lifetime. It recomputes frame scores and ordered pairs each time; no final-answer cache is used. Both runs use CPU, four PyTorch threads, identical weights, the same image resolution policy, the same index and the same 24 public queries. Each condition receives one full warm-up pass followed by three full passes, timing all 72 individual queries. Uncached text feature extraction is inside the timer. There is no separate visual verifier. GPU synchronization is unnecessary for these CPU runs.

Warm median: 31.00 ms baseline versus 0.302 ms cached. Warm p95: 47.85 ms versus 1.228 ms. The 28 cached text vectors add 57,344 raw float32 bytes plus Python overhead. Both modes produced exactly equal answer JSON. Thus this optimization changes repeated-search cost without changing ranked evidence. It does not improve a new query's first encoding or persist across separate CLI invocations. Repeated unseen queries still require encoding, and the in-memory cache is currently unbounded.

Fresh-process first-answer times were 7.385 s baseline and 10.761 s cached, recorded separately in cold_baseline.json and cold_cached.json. They include imports, model/index loading and first-query processing, but exclude interpreter launch and model download. OS filesystem caches were not flushed. These single runs do not establish a startup benefit; the cache only helps repeated text. The older cold_start_seconds fields in benchmark.json come from two engines in the same process and are not fresh-process measurements.

The index was reused without changes: 480 sampled original frames, 2,880 image views, 246.27 seconds to build, and 5,495,219 bytes on disk. Raw image embeddings occupy 5,898,240 bytes. These indexing measurements were recorded in Stage 2 on the same inputs and device; Stage 4 changes search only. Baseline and optimized search use the identical file.

## Evidence and failures

The final 24 answers are in the repository-root answers.json. Stage 3's frozen outputs for the same query list are in stage3_answers.json. Cached and uncached Stage 4 answers are retained separately. Candidate evidence and selected reference timestamps are in ../answers.temporal.json; candidates.jpg shows the final three temporal candidates before rejection.

- **Q22, V2 21.0 s:** the candidate visibly contains the white bus in the foreground, with a reference cyclist candidate at 32.5 s. The final answer is NOT_FOUND because the pair score (0.2457) falls below the inherited 0.2852 threshold. This is a rejection failure on a plausible temporal candidate. The bus is already passing the lift at the selected timestamp; an earlier frame might show the exact crossing more clearly.
- **Q18, V4 59.0 s:** the hallway candidate remains FOUND despite no visible yellow motorcycle helmet. Its scene similarity is high enough to pass the threshold. Ordered retrieval adds no protection to this non-temporal attribute mismatch.

Q23 selects V4 20.5 s with an earlier 17.5 s reference, but is also rejected (0.2428). The upright person is visible; shoulder-bag placement and the reference action need closer verification. Q24 selects V3 54.5 s and an earlier reference at 23.5 s. The target shows the dark-clothed person approaching the drinks table, but a timestamp inequality alone does not prove that the reference frame depicts arrival. These are limitations, not claimed accuracy gains.

## Verification and decisions

Ten automated tests passed, including clause orientation and ordered matching across video boundaries. The benchmark asserts exact equality of the optimized and uncached answers. The public CLI generated one answer per query. Existing negative-rejection and retrieval tests remain in the suite.

Accepted suggestion: cache text embeddings, supported by equal answers and the measured warm-latency reduction. Changed suggestion: use ordered evidence pairs instead of encoding the entire temporal sentence once. Rejected claim: chronological frame selection proves the event sequence; the chosen reference frames still need semantic verification. Earlier stages used AI assistance; the work and limitations are recorded in AGENT_LOG.md. No claims of successful supervised-interview completion are made.

## Reproduce

With the existing Python environment and model cache configured:

```powershell
python main.py index --videos data/stage2/videos --out data/stage4/index
python main.py search --index data/stage4/index --queries stage4/queries_all.json --out answers.json
python stage4_benchmark.py
python stage4_cold.py baseline
python stage4_cold.py cached
python -m unittest -v
```

The benchmark helpers use the existing data/stage2/improved_index to avoid repeating image extraction. Use --legacy on search to reproduce Stage 3, or --no-rejection to reproduce Stage 2. New video IDs and queries require no source edits to the public CLI. Original footage and weights remain excluded from Git.
