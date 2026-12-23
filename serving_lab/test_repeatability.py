import unittest

from serving_lab.repeatability import by_input, classify, full_blocks


class RepeatTests(unittest.TestCase):
    def test_same_match_count_can_hide_distinct_behaviour(self):
        r = classify([("a","b"), ("c","b"), ("b","a")], ("a","b"))
        self.assertEqual(r["mismatched"], 3)
        self.assertFalse(r["repeatable_off"])
        self.assertFalse(r["disjoint"])
        self.assertEqual(r["pairs"], [[0,1],[2,1],[1,0]])
        self.assertEqual(r["single"], [0,1])

    def test_check_identity_across_runs_and_control(self):
        def batch(*keys):
            return [dict(turn=0, session=i, output_sha256=k) for i, k in enumerate(keys)]
        pair = batch("a","b","c"), batch("x","y","z")
        control = batch("a","x","c"), batch("x","y","c")
        turn = by_input([pair]*3, control)["turns"][0]
        self.assertEqual(turn["changed_in_all_pairs"], [1,2])
        self.assertEqual(turn["stable_separation"], [1])
        self.assertEqual(turn["matched"], 0)
        with self.assertRaises(ValueError):
            by_input([pair]*3, [control[0][::-1], control[1]])

    def test_page_estimate_full_prefix_ragged_and_exact_match(self):
        a = list(range(888))
        b, c = list(range(916)), list(range(944))
        self.assertEqual(full_blocks([a,b,c], 16), [0,880,912])
        self.assertEqual(full_blocks([a[:32], a[:32], [999]+a[1:], a[:33]], 16), [0,16,0,32])
        with self.assertRaises(ValueError):
            full_blocks([a], 0)
