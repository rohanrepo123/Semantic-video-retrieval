# Stage 1 agent log

- Instruction: use the supplied Stage 1 packet to implement persistent semantic video
  retrieval with the exact index/search interface, answer all queries, inspect evidence,
  and publish a reproducible checkpoint.
- Check: four unittest cases exercise ranking, invalid input, actual synthetic video
  decoding/RGB/timestamps, and searching saved embeddings without source videos.
  All four passed in the isolated Python 3.13 environment.
- Decision: retain an exact CLIP baseline, preserve unedited model outputs, and report
  semantic failures using the contact sheet. Do not substitute manually selected answers.
- Environment issue: the system Python 3.14 NumPy build emitted numerical warnings and
  a model-import process failed. A clean Python 3.13 environment resolved dependency
  isolation. D: ran out of space during setup, so runtime and weights were put on C:.
- AI assistance: OpenAI Codex authored and tested code. No other coding agents were used.
- Evidence check: actual separate-process search generated five answers. Contact-sheet
  inspection found four plausible matches and one temporal failure. A controlled prompt
  ablation changed Q05 from a bus frame at 19.0 s to a pedestrian at 56.5 s when the
  absence clause was removed. Decision: document this failure and preserve the baseline
  answers for subsequent checkpoints instead of hand-editing them.

## Stage 2 — files-only preparation

- User instruction: create files and provide commands; do not execute the workload.
- Read Stage 2 READ_ME.md and queries. Preserved baseline_main.py before changing the
  primary entry point; retrieval.py remains unchanged.
- Static review only: designed six image views per frame, one fused score per original
  timestamp, and schema detection so old indexes remain searchable.
- Proposed check: edge-object retention and context-aware fusion in test_stage2.py.
  Status: NOT RUN. No Stage 2 baseline, model run, footage inspection, or Git command run.
- Decision: supply a frozen-baseline-first runbook and pending notes, and make no claim
  about improved accuracy. Drafting the change preceded baseline execution because of
  the user's files-only constraint; this differs from the packet's preferred chronology.
- Stage 2 executed: frozen baseline and six-view run on 480 frames; six tests passed. Contact sheets showed Q08 improved, Q07 regressed, and Q05 remained wrong. Decision: retain both methods and report the mixed result without editing answers.
- Stage 3: saved all 20 Stage 2 outputs before changing search. Fitted a scalar threshold using Q01,Q02,Q14,Q16 only. Eight tests passed. Evaluation showed overlapping positive/negative scores, a retained false helmet match and genuine matches lost; documented a negative result.
- Stage 4: replaced whole-sentence temporal retrieval with ordered within-video evidence pairs. Ten tests passed. Three timed passes after warm-up showed identical cached/uncached answers and faster repeated search. Retained threshold and attribute failures in the report. User requested local completion without pushing.
