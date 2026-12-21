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
