import unittest
import numpy as np
from temporal import clauses, ordered_scores

class TemporalTests(unittest.TestCase):
    def test_requested_event_is_not_anchor(self):
        self.assertEqual(clauses('After bending, show standing'), ('standing','bending','after'))
        self.assertEqual(clauses('bus before cyclist'), ('bus','cyclist','before'))

    def test_order_and_video_boundaries(self):
        f=[{'video':'a','seconds':0},{'video':'a','seconds':1},{'video':'b','seconds':0}]
        scores, witness=ordered_scores(np.array([1,1,1]),np.array([.5,.9,1]),f,'after')
        self.assertEqual(witness.tolist(),[-1,0,-1])
        self.assertTrue(np.isneginf(scores[2]))
