"""Small handmade tracks with known answers. Run: python -m unittest discover tests"""
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from trips import CFG, assign_set, crossing, drop_jumps, inside, set_of, ship_trips

M, H = 60, 3600
BOX = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]       # port area: latitude 0-1, longitude 0-1
RULES = dict(max_gap_hours=6, follow_up_hours=72, min_hours_outside=6, reporting_gap_minutes=10,
             max_arrival_gap_minutes=60, min_fixes=2)
CLEAN = dict(max_knots=40, min_jump_km=1, reset_fixes=5, reset_minutes=10)
FAR = 1000 * H                                               # data ends long after the track


def trips(points, end=FAR, **rules):
    """points: (time, longitude) at latitude 0.5; the port area starts at longitude 0."""
    t, lon = zip(*points)
    return ship_trips(list(t), [0.5] * len(t), list(lon), end, BOX, RULES | rules)


class Jumps(unittest.TestCase):
    def test_single_jump_removed(self):
        lon = [0.00, 0.01, 5.00, 0.02, 0.03]
        self.assertEqual(drop_jumps([0, 300, 600, 900, 1200], [0] * 5, lon, CLEAN), [0, 1, 3, 4])

    def test_old_positions_sent_again_are_removed(self):
        t = [0, 3600, 7200, 7201, 7202, 7260]
        lon = [0.0, 0.3, 0.6, 0.1, 0.2, 0.605]
        self.assertEqual(drop_jumps(t, [0] * 6, lon, CLEAN), [0, 1, 2, 5])

    def test_normal_sailing_kept(self):
        t = [i * 60 for i in range(20)]
        self.assertEqual(drop_jumps(t, [0] * 20, [i * 0.005 for i in range(20)], CLEAN), list(range(20)))

    def test_new_place_accepted_after_enough_agreeing_positions(self):
        t = [0] + [60 + i * 180 for i in range(6)]
        self.assertEqual(drop_jumps(t, [0] * 7, [0.0] + [5.0] * 6, CLEAN), [0, 5, 6])

    def test_past_data_only(self):
        t = [0, 300, 600, 900, 1200, 1500]
        lon = [0.00, 0.01, 5.00, 0.02, 7.00, 0.03]
        full = drop_jumps(t, [0] * 6, lon, CLEAN)
        for n in range(1, 7):                                # later points never change earlier decisions
            self.assertEqual(drop_jumps(t[:n], [0] * n, lon[:n], CLEAN), [i for i in full if i < n])


class Area(unittest.TestCase):
    def test_inside_and_crossing(self):
        self.assertTrue(inside(0.5, 0.5, BOX))
        self.assertFalse(inside(0.5, -0.1, BOX))
        self.assertAlmostEqual(crossing((0.5, -0.1), (0.5, 0.3), BOX), 0.25)

    def test_frozen_port_area(self):
        p = CFG["area"]["polygon"]
        self.assertTrue(inside(33.74, -118.21, p))           # harbour
        self.assertTrue(inside(33.65, -118.20, p))           # Precautionary Area
        self.assertTrue(inside(33.69, -118.13, p))           # Anchorage F
        self.assertFalse(inside(33.55, -118.20, p))          # south of the boundary
        self.assertFalse(inside(33.65, -118.35, p))          # western approach lane


class Arrivals(unittest.TestCase):
    def test_arrival_time_is_the_boundary_crossing(self):
        r = trips([(0, -0.3), (5 * M, -0.2), (10 * M, -0.1), (14 * M, 0.1), (20 * M, 0.2)])
        self.assertEqual(len(r), 1)
        self.assertEqual((r[0]["label"], r[0]["reason"], r[0]["arrival"]), ("arrived", "entered port area", 12 * M))

    def test_arrival_in_short_gap_is_estimated(self):
        r = trips([(0, -0.3), (5 * M, -0.2), (45 * M, 0.2)])[0]
        self.assertEqual((r["label"], r["arrival"], r["drop"]), ("arrived", 25 * M, False))
        self.assertIn("estimated", r["reason"])

    def test_arrival_in_long_gap_is_dropped(self):
        for gap in (2 * H, 10 * H):                          # below and above the trip-splitting limit
            r = trips([(0, -0.3), (5 * M, -0.2), (5 * M + gap, 0.2)])[0]
            self.assertTrue(r["drop"])
            self.assertIsNone(r["arrival"])

    def test_ship_already_in_port_is_not_an_arrival(self):
        self.assertEqual(trips([(0, 0.5), (H, 0.5), (2 * H, 0.5)]), [])

    def test_short_step_outside_is_the_same_visit(self):
        self.assertEqual(trips([(0, 0.5), (H, -0.01), (2 * H, 0.5)]), [])

    def test_leaving_and_coming_back(self):
        r = trips([(0, 0.5)] + [(i * 5 * H, -0.5) for i in range(1, 4)] + [(15 * H + 10 * M, 0.5)])
        self.assertEqual([(x["start_type"], x["label"]) for x in r], [("left_port", "arrived")])


class Gaps(unittest.TestCase):
    def test_long_gap_splits(self):
        r = trips([(0, -3), (H, -2.9), (8 * H, -2), (9 * H, -1.9)])
        self.assertEqual([(x["start"], x["last"], x["start_type"]) for x in r],
                         [(0, H, "first_seen"), (8 * H, 9 * H, "after_gap")])

    def test_gap_at_the_limit_does_not_split(self):
        self.assertEqual(len(trips([(0, -3), (H, -2.9), (7 * H, -2), (8 * H, -1.9)])), 1)

    def test_lost_then_entered_is_unknown_not_a_non_arrival(self):
        r = trips([(0, -3), (H, -2.9), (8 * H, -.5), (9 * H, -.1), (9 * H + 5 * M, .1)])
        self.assertEqual([x["label"] for x in r], ["unknown", "arrived"])


class NonArrivals(unittest.TestCase):
    def test_did_not_arrive(self):
        self.assertEqual(trips([(0, -3), (H, -4)])[0]["label"], "did_not_arrive")

    def test_unknown_when_data_ends_too_soon(self):
        self.assertEqual(trips([(0, -3), (H, -2)], end=H + 72 * H - 1)[0]["label"], "unknown")
        self.assertEqual(trips([(0, -3), (H, -2)], end=H + 72 * H)[0]["label"], "did_not_arrive")

    def test_arrival_after_follow_up_does_not_count(self):
        self.assertEqual(trips([(0, -3), (H, -2.9), (H + 73 * H, 0.5)])[0]["label"], "did_not_arrive")

    def test_single_position_is_dropped(self):
        self.assertTrue(trips([(0, -3)])[0]["drop"])


class Splits(unittest.TestCase):
    CFG = dict(download=dict(start=date(2025, 6, 1)), split=dict(train=[1, 5], validate=[6, 6], test=[7, 8]))

    @staticmethod
    def at(*a):
        return datetime(*a, tzinfo=timezone.utc).timestamp()

    def put(self, start, end, drop=False):
        return assign_set(dict(start=start, end=end, drop=drop, reason="r"), self.CFG)[0]

    def test_exact_boundaries(self):
        a = self.at
        for when, want in ((a(2025, 6, 1), "train"), (a(2025, 7, 5, 23, 59, 59), "train"), (a(2025, 7, 6), "validate"),
                           (a(2025, 7, 12, 23, 59, 59), "validate"), (a(2025, 7, 13), "test"),
                           (a(2025, 7, 26, 23, 59, 59), "test"), (a(2025, 7, 27), None)):
            self.assertEqual(set_of(when, self.CFG), want)

    def test_training_trips_must_finish_in_training(self):
        a = self.at
        self.assertEqual(self.put(a(2025, 7, 5, 23), a(2025, 7, 6, 1)), "dropped")
        self.assertEqual(self.put(a(2025, 7, 4), a(2025, 7, 5)), "train")

    def test_later_sets_use_the_starting_week(self):
        a = self.at
        self.assertEqual(self.put(a(2025, 7, 12, 23), a(2025, 7, 13, 1)), "validate")
        self.assertEqual(self.put(a(2025, 7, 12), a(2025, 7, 28)), "validate")
        self.assertEqual(self.put(a(2025, 7, 13), a(2025, 7, 14)), "test")
        self.assertEqual(self.put(a(2025, 7, 26), a(2025, 7, 28)), "test")
        self.assertEqual(self.put(a(2025, 7, 27, 1), a(2025, 7, 28)), "dropped")

    def test_dropped_trip_never_enters_a_set(self):
        a = self.at
        self.assertEqual(self.put(a(2025, 6, 2), a(2025, 6, 3), drop=True), "dropped")


if __name__ == "__main__":
    unittest.main()
