"""Proposed regression tests; not run during the files-only Stage 2 preparation."""
import unittest
import numpy as np

from stage2_retrieval import image_views, fuse_scores, select_results


class SmallObjectTests(unittest.TestCase):
    def test_edge_object_survives_views_and_tiles_cover_frame(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[0:4, 0:4] = [255, 0, 0]
        # A 100x100 center crop of this wide frame loses the edge object.
        self.assertFalse((image[:, 50:150, 0] == 255).any())
        views = list(image_views(image))
        self.assertEqual(len(views), 6)
        coverage = np.zeros(image.shape[:2], dtype=bool)
        for name, (x0, y0, x1, y1), view in views[2:]:
            coverage[y0:y1, x0:x1] = True
            self.assertEqual(view.shape[0], view.shape[1])
        self.assertTrue(coverage.all())
        self.assertTrue((views[2][2][:, :, 0] == 255).any())

    def test_context_limits_spurious_crop_and_one_result_per_frame(self):
        # Strong isolated crop match should not automatically beat a coherent scene.
        view_scores = np.array([[.8] * 6, [.1, 1., .1, .1, .1, .1]])
        scores = fuse_scores(view_scores)
        self.assertGreater(scores[0], scores[1])
        frames = [{"video": "new.mp4", "frame": 10, "seconds": 1.},
                  {"video": "new.mp4", "frame": 40, "seconds": 4.}]
        ranked = select_results(scores, frames, view_scores[:, 0], view_scores)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["frame"], 10)


if __name__ == "__main__":
    unittest.main()
