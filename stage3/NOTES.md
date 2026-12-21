# Stage 3: rejection experiment (negative result)

All 20 queries were first run through the frozen Stage 2 six-view index without rejection. Baseline answers and evidence are saved here. The new rule returns NOT_FOUND when the maximum fused score is below 0.28523048758506775. Retained matches keep their original video, timestamp and score. Query IDs and wording are not used by the rejection rule.

Calibration: Q01 and Q02 are positive; Q14 and Q16 are negative. The threshold is the midpoint between the largest calibration-negative score and the smallest calibration-positive score. Both calibration positives survive and both negatives are rejected (4/4). This tiny, easy subset does not establish generalization. The other 16 queries were excluded from threshold fitting. Their baseline outputs were visible during inspection, so evaluation is not a blind or independently collected benchmark. No threshold adjustment was made after the evaluation outcome.

## Visible evidence and evaluation

The saved negative_evidence.jpg shows the seven new queries before rejection. Q14 shows a gym with pedestrians and no cyclist. Q16 shows the white bus, not a yellow school bus. Q18 shows people without a bright yellow helmet. Q20 shows the waiting room without a red bicycle. These are visible mismatches at the selected frames; they do not prove absence throughout every frame of the archive. The negatives are working manual labels based on the supplied footage and scene review, not hidden ground truth.

On the two evaluation negative queries Q18 and Q20, rejection succeeds only for Q20: 1/2 false matches rejected. Q18 remains a false match with a score of 0.3066. Across all four manually labeled negatives, three are rejected; two of those were calibration examples.

On the 14 evaluation queries treated as positive requests, five remain FOUND: Q03, Q09, Q10, Q12 and Q13. To avoid conflating request presence with correct localization, the explicit per-query decisions below are authoritative. Q04, Q06, Q08 and Q17 are clear examples of genuine visible matches lost. Q15 already returned the wrong hallway despite asking for the waiting-room sign; rejecting that result does not solve retrieval of the sign. Q05 was already a temporal mismatch. Q11 and Q19 need closer action/attribute verification. Q12 and Q13 remain FOUND but their action timing was not established by a still frame.

| Query | Decision | Evidence/interpretation |
|---|---|---|
| Q01 | FOUND | Calibration positive retained |
| Q02 | FOUND | Calibration positive retained |
| Q03 | FOUND | Visible cyclist retained |
| Q04 | NOT_FOUND | Genuine seated-person/pink-bench match lost |
| Q05 | NOT_FOUND | Incorrect bus frame rejected; requested event still not located |
| Q06 | NOT_FOUND | Genuine backpack match lost |
| Q07 | NOT_FOUND | Prior weak hydrant result rejected; absence not established |
| Q08 | NOT_FOUND | Stage 2 dispenser improvement lost |
| Q09 | FOUND | Snack table retained |
| Q10 | FOUND | Gym/person scene retained; spatial relation needs review |
| Q11 | NOT_FOUND | Ambiguous action result rejected |
| Q12 | FOUND | Gym result retained; reaching timing uncertain |
| Q13 | FOUND | Hallway result retained; getting-up timing uncertain |
| Q14 | NOT_FOUND | Calibration negative rejected |
| Q15 | NOT_FOUND | Wrong-room result rejected; true sign remains unretrieved |
| Q16 | NOT_FOUND | Calibration negative rejected |
| Q17 | NOT_FOUND | Visible light handbag beside light-clothed person lost |
| Q18 | FOUND | False helmet match remains |
| Q19 | NOT_FOUND | Exchange/eyewear details need closer verification |
| Q20 | NOT_FOUND | Evaluation negative rejected |

The 16-query evaluation set retains six answers: Q03,Q09,Q10,Q12,Q13,Q18. Five are positive-request answers and one is the negative helmet query. It rejects ten, including Q20 and nine positive requests. This is a poor acceptance tradeoff. The hypothesis that one threshold is sufficient is not supported. Positive and negative scores overlap, and prominent scene nouns can dominate incorrect attributes. A future verifier should check requested objects, colors and relations explicitly, using separate calibration data. No such verifier is claimed here.

## Reproduce

Reuse the Stage 2 index (no reindexing is necessary):

```powershell
python main.py search --index data/stage2/improved_index --queries stage3/queries_all.json --out stage3/baseline_answers.json --no-rejection
python stage3_evaluate.py
python main.py search --index data/stage2/improved_index --queries stage3/queries_all.json --out stage3/updated_answers.json
python -m unittest -v
```

Eight tests passed, including threshold-boundary handling, exact NOT_FOUND schema and nonfinite-score rejection. Both baseline and updated results contain all 20 IDs. Comparison.json records every before/after decision. The score is a ranking score, not a probability. This checkpoint intentionally preserves the failed threshold experiment rather than editing answers or tuning on every provided query.
