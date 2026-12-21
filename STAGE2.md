# Stage 2 execution instructions

Stage 2 was executed and measured. Results are in stage2/RESEARCH_NOTES.md. These commands reproduce the run in a fresh workspace.
Run these commands yourself from `D:\AI2see`, in order. They use the runtime and cached
weights already created for Stage 1, so no new installation is needed if those still exist.

## 1. Set the Python runtime and cache

```powershell
Set-Location D:\AI2see
$py = 'C:\Users\kumar\.codex\visualizations\2026\12\20\01a2948c-f6ef-7122-aba4-50b2ffa1255a\runtime\Scripts\python.exe'
$env:HF_HOME = 'C:\Users\kumar\.codex\visualizations\2026\12\20\01a2948c-f6ef-7122-aba4-50b2ffa1255a\model-cache'
$env:HF_HUB_OFFLINE = '1'
```

If using another computer, create a Python 3.13 environment with requirements-lock.txt,
set `$py` to its Python executable, and allow the first model download by unsetting
HF_HUB_OFFLINE. Keep model weights and original footage outside tracked files.

## 2. Prepare all four videos and all 13 queries

```powershell
& $py stage2_tools.py prepare
```

This creates same-drive hard links in ignored `data/stage2/videos` without duplicating
video bytes, and combines Q01–Q13 into `stage2/queries_all.json`. It does not alter source
videos. If hard links fail, manually place the four videos in one local folder and pass
that folder to subsequent commands. Preserve the generated combined query JSON.

## 3. Run the frozen Stage 1 baseline FIRST

```powershell
& $py baseline_main.py index --videos data/stage2/videos --out data/stage2/baseline_index
& $py baseline_main.py search --index data/stage2/baseline_index --queries stage2/queries_all.json --out stage2/baseline_answers.json
& $py contact_sheet.py --videos data/stage2/videos --queries stage2/queries_all.json --answers stage2/baseline_answers.json --out stage2/baseline_contact_sheet.jpg
```

`baseline_main.py` is an unmodified copy of the Stage 1 interface; `retrieval.py` is
unchanged. The authoritative frozen checkpoint is commit
`a57d90839ae1768806e1963cc259bc1b97ffda3f`.

**Pause here:** inspect a miss in original footage, including neighboring frames.
Fill in the pre-improvement section of `stage2/RESEARCH_NOTES.md` before proceeding.
The packet asks for a baseline run before editing. Because you requested files only,
the proposed implementation was drafted first but no experiment has been run; this
chronology is disclosed in the agent log. Keep baseline results separate and unchanged.

## 4. Test, then run the proposed improvement

```powershell
& $py -m unittest -v
& $py main.py index --videos data/stage2/videos --out data/stage2/improved_index
& $py main.py search --index data/stage2/improved_index --queries stage2/queries_all.json --out stage2/improved_answers.json
& $py contact_sheet.py --videos data/stage2/videos --queries stage2/queries_all.json --answers stage2/improved_answers.json --out stage2/improved_contact_sheet.jpg
```

Stop if a command fails. The new tests target crop loss at the edge of a wide frame and
context-aware score fusion. They are written but unrun. `main.py index` now defaults to
the six-view method; `--method baseline` selects the old method. Search auto-detects the
saved index format. The required `python main.py index/search` interface is retained.

Use a new index output directory when repeating an experiment: overwriting is blocked.
No new model is introduced. Six views mean approximately six times the image inference
work and raw embedding storage compared with a full-frame baseline on the same archive.

## 5. Generate paired evidence and cost comparisons

```powershell
& $py stage2_tools.py compare --videos data/stage2/videos --before stage2/baseline_answers.json --after stage2/improved_answers.json --before-index data/stage2/baseline_index --after-index data/stage2/improved_index
```

Open `stage2/comparison/comparison.md`. Each query gets side-by-side top-three frames
and a table comparing scores on the **same original frames** (the union of both top-three
sets). Global-score agreement is checked to catch changed weights or preprocessing.
Index metric files are copied into the report directory; query latency comes from each
answer's metrics sidecar. Do not compare Stage 1 two-video timings with Stage 2 four-video
timings as though they measured only the pipeline change.

Fill in manual relevance judgments and the results section of RESEARCH_NOTES.md.
Discuss all five earlier queries as well as the eight new queries. Record failures,
regressions, indexing time, index size, warm latency, and embedding storage. A changed
score or timestamp by itself is not an accuracy improvement.

## 6. Commit and push only after reviewing results

```powershell
git add main.py baseline_main.py stage2_retrieval.py stage2_tools.py test_stage2.py STAGE2.md stage2 README.md CHANGELOG.md AGENT_LOG.md
git diff --cached --stat
git diff --cached --check
git commit -m "Stage 2: evaluate multiscale retrieval for small objects"
git push origin main
git rev-parse HEAD
```

Inspect staged filenames before committing: no original MP4s, ZIP packets, caches, model
weights, or secrets. Submit the repository URL and the resulting full commit SHA.
Do not submit this unexecuted draft as though evaluation were complete.
