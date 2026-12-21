import tempfile
import unittest
import argparse
import json
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from retrieval import load_index, normalize, rank, sample_frames
from main import search


class RetrievalTests(unittest.TestCase):
    def test_search_uses_saved_index_without_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = {"schema": 1, "model": "test", "revision": "test",
                        "frames": [{"video": "unseen-id.mp4", "seconds": 4.2, "frame": 42}]}
            np.savez(root / "frames.npz", embeddings=np.array([[1., 0.]]), metadata=json.dumps(metadata))
            (root / "queries.json").write_text(json.dumps([{"id": "new-query", "text": "a scene"}]))
            with patch("main.Encoder") as mocked:
                mocked.return_value.encode.return_value = np.array([[1., 0.]])
                mocked.return_value.device = "cpu"
                search(argparse.Namespace(index=root, queries=root / "queries.json", out=root / "answers.json", device="cpu"))
            answers = json.loads((root / "answers.json").read_text())
            self.assertEqual(answers, [{"id": "new-query", "status": "FOUND", "video_id": "unseen-id", "time_s": 4.2, "score": 1.0}])

    def test_ranking_and_video_scoped_suppression(self):
        frames = [{"video": "a", "seconds": 0}, {"video": "a", "seconds": 1},
                  {"video": "b", "seconds": 0}, {"video": "a", "seconds": 5}]
        vectors = normalize([[1, 0], [.99, .01], [.9, .1], [0, 1]])
        results = rank(vectors, frames, [1, 0], k=3, gap=2)
        self.assertEqual([(r["video"], r["seconds"]) for r in results], [("a", 0), ("b", 0), ("a", 5)])
        self.assertAlmostEqual(results[0]["score"], 1)

    def test_invalid_vectors_and_options(self):
        for value in ([[0, 0]], [[float("nan"), 1]]):
            with self.assertRaises(ValueError):
                normalize(value)
        with self.assertRaises(ValueError):
            rank(np.ones((1, 2)), [{}], [1, 1], k=0)

    def test_real_video_decode_sampling_and_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
            self.assertTrue(writer.isOpened())
            for _ in range(25):
                image = np.zeros((32, 32, 3), np.uint8)
                image[:, :, 2] = 255
                writer.write(image)
            writer.release()
            frames = list(sample_frames(path, 1.0))
            self.assertEqual([f[0] for f in frames], [0, 10, 20])
            np.testing.assert_allclose([f[1] for f in frames], [0, 1, 2], atol=.01)
            self.assertGreater(frames[0][2][0, 0, 0], 240)
            self.assertLess(frames[0][2][0, 0, 2], 10)


if __name__ == "__main__":
    unittest.main()
