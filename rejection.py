"""Scalar rejection experiment; independent of query IDs and wording."""
import math


def reject_answers(answers, threshold):
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    return [dict(a) if a.get("status") == "FOUND" and math.isfinite(a["score"]) and a["score"] >= threshold
            else {"id": a["id"], "status": "NOT_FOUND"} for a in answers]
