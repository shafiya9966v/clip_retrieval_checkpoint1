import unittest

import numpy as np

from clip_retrieval.embedder import VIEWS_PER_FRAME, make_views


class SmallObjectViews(unittest.TestCase):
    """Q06 failure: a small backpack barely registered in the whole frame."""

    def test_crops_cover_every_pixel(self):
        frame = np.arange(1080 * 1920).reshape(1080, 1920)
        views = make_views(frame)
        self.assertEqual(len(views), VIEWS_PER_FRAME)
        covered = np.unique(np.concatenate([v.ravel() for v in views[1:]]))
        self.assertEqual(covered.size, frame.size)

    def test_small_object_fills_more_of_a_crop(self):
        frame = np.zeros((1080, 1920), dtype=np.uint8)
        frame[100:140, 100:140] = 1
        views = make_views(frame)
        best_crop = max(v.mean() for v in views[1:])
        self.assertGreaterEqual(best_crop, 3 * views[0].mean())


if __name__ == "__main__":
    unittest.main()
