"""Fit only on four declared calibration examples; report the remaining set separately."""
import json
from pathlib import Path
from baseline_main import write_json
from rejection import reject_answers

root = Path(__file__).parent / "stage3"
answers = json.loads((root / "baseline_answers.json").read_text())
calibration = {"Q01": True, "Q02": True, "Q14": False, "Q16": False}
positive = [a["score"] for a in answers if calibration.get(a["id"]) is True]
negative = [a["score"] for a in answers if calibration.get(a["id"]) is False]
if max(negative) >= min(positive):
    raise ValueError("Calibration classes overlap; revise the experiment explicitly")
threshold = (max(negative) + min(positive)) / 2
write_json(root / "rejection_config.json", {"threshold": threshold, "calibration": calibration,
    "rule": "FOUND iff top fused score >= threshold", "selection": "midpoint between maximum calibration negative and minimum calibration positive"})
updated = reject_answers(answers, threshold)
write_json(root / "updated_answers.json", updated)
rows = []
for a, b in zip(answers, updated):
    rows.append({"id": a["id"], "split": "calibration" if a["id"] in calibration else "evaluation",
                 "score": a["score"], "before": a["status"], "after": b["status"]})
write_json(root / "comparison.json", rows)
print(json.dumps({"threshold": threshold, "retained": [a["id"] for a in updated if a["status"] == "FOUND"]}))
