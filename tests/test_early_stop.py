import itertools
import unittest

from clip_retrieval.early_stop import check_until_pass


class EarlyStop(unittest.TestCase):
    def test_same_decision_as_checking_every_frame(self):
        values = [0.0, 0.039, 0.04, 0.5]
        for scores in itertools.product(values, repeat=3):
            best, checks = check_until_pass(lambda s: s, scores, 0.04)
            self.assertEqual(best >= 0.04, max(scores) >= 0.04)
            self.assertLessEqual(checks, 3)

    def test_stops_at_first_passing_frame(self):
        self.assertEqual(check_until_pass(lambda s: s, [0.9, 0.0, 0.0], 0.04)[1], 1)
        self.assertEqual(check_until_pass(lambda s: s, [0.0, 0.0, 0.0], 0.04)[1], 3)


if __name__ == "__main__":
    unittest.main()
