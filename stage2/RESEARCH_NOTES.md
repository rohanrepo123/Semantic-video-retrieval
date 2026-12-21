# Stage 2 measured comparison

The frozen Stage 1 baseline and proposed six-view method were run on the same four videos and all 13 queries. Both used CLIP ViT-B/32 revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` and 0.5-second sampling. Answers and contact sheets are saved separately. See `comparison/comparison.md` for paired top-three frames and same-frame scores.

The main clear gain is Q08: baseline V4 11.5 s shows a hallway snack table; six-view V3 43.5 s shows the gym and the silver dispenser table by the bleachers. This fits the prior hypothesis that a small peripheral object may be lost in a whole-frame view. The image alone does not prove that a crop, rather than scene composition, caused the gain. Q07 regresses: baseline V2 55.0 s shows a foreground pedestrian and the small red hydrant in grass; six-view V2 24.5 s has no clearly visible hydrant. The max local score may favor an irrelevant patch. A negative spatial result is also visible for Q10: both frames contain a red-shirted person, but the new timestamp is different; the single-frame ranker has no explicit geometry check for the entire chair block.

| ID | Baseline | Six-view | Visual review |
|---|---|---|---|
| Q01 | V1 47.0 | V1 47.0 | Same valid waiting area |
| Q02 | V2 18.5 | V2 20.5 | Both show bus in foreground |
| Q03 | V2 35.5 | V2 35.5 | Same visible bicycle rider |
| Q04 | V1 8.5 | V1 8.5 | Same pink bench and seated person |
| Q05 | V2 19.0 | V2 20.5 | Both wrong; bus still present |
| Q06 | V1 39.5 | V1 39.5 | Same backpack on black bench |
| Q07 | V2 55.0 | V2 24.5 | Regression; hydrant not clear in new frame |
| Q08 | V4 11.5 | V3 43.5 | Improvement; gym dispenser table now shown |
| Q09 | V4 21.0 | V4 21.0 | Same hallway snack table; packets are small |
| Q10 | V3 0.0 | V3 38.5 | Both show red top left of chairs; confirm relation in full resolution |
| Q11 | V1 4.0 | V1 4.0 | Same frame; exact shoe/hair details remain hard to verify |
| Q12 | V3 8.0 | V3 17.0 | Same gym; reaching action uncertain from a still frame |
| Q13 | V4 58.0 | V4 58.0 | Same frame; getting-up motion uncertain from a still frame |

The improvement is mixed, so the six-view method remains an experiment rather than a proven replacement. Exact object attributes and motion need closer frame review or a targeted verifier. The shipped `main.py` defaults to six-view search for Stage 2; `--method baseline` and `baseline_main.py` reproduce the control.

| Measure | Baseline | Six-view |
|---|---:|---:|
| Original frames sampled | 480 | 480 |
| CLIP image views encoded | 480 | 2,880 |
| Indexing time | 56.02 s | 246.27 s |
| Index size | 918,293 B | 5,495,219 B |
| Warm query median | 19.60 ms | 13.89 ms |
| Raw image embedding storage | 983,040 B | 5,898,240 B |

The warm-query medians were measured in separate runs and should not be read as evidence that extra views accelerate search. Model and index loading were excluded. Peak process memory was not measured; raw embedding bytes exclude weights, image batches, metadata, and temporary copies. Indexing was 4.4× slower and the compressed index was 6.0× larger.

Six automated tests passed: the four Stage 1 tests and two crop/fusion tests. The Stage 2 edge-object test checks that overlapping tiles preserve an object lost by a center crop. It tests the proposed failure mechanism, not semantic accuracy on the videos. Both required index/search commands ran successfully for both methods. Visual judgments above came from the two contact sheets. No answers were hand edited.

Stage 2 packet credits are in `CREDIT_Stage2.txt`. The original videos and model weights remain outside Git.
