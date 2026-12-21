import unittest
from rejection import reject_answers


class RejectionTests(unittest.TestCase):
    def test_boundary_and_exact_rejection_schema(self):
        a = [{"id": "arbitrary", "status": "FOUND", "video_id": "unseen", "time_s": 1, "score": .3},
             {"id": "other", "status": "FOUND", "video_id": "unseen", "time_s": 2, "score": .2}]
        result = reject_answers(a, .3)
        self.assertEqual(result[0], a[0])
        self.assertEqual(result[1], {"id": "other", "status": "NOT_FOUND"})
        self.assertEqual(a[1]["status"], "FOUND")

    def test_nonfinite_score_is_rejected(self):
        self.assertEqual(reject_answers([{"id": "x", "status": "FOUND", "score": float("nan")}], .2),
                         [{"id": "x", "status": "NOT_FOUND"}])
