"""Known answers for points, features, targets and scores, and proof that features ignore the future."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import baselines as B
import features as F

H, M = 3600, 60
CFG = dict(
    ships=dict(port=[0.5, 0.5]),
    area=dict(polygon=[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]),
    trips=dict(max_gap_hours=12),
    points=dict(horizon_hours=48, stopped_knots=1.0, stop_gap_hours=1, recent_port_hours=48, waiting_km=200,
                waiting_max_age_hours=3),
    baseline=dict(bands_km=[0, 100, 1000], rule_km=[100, 500], rule_degrees=[30, 90]))
DEG = 111.19                                                  # km per degree at the equator


def ship(t, lon, sog, cog=90.0, status=0, lat=0.5):
    n = len(t)
    full = lambda v: np.array(v, float) if np.ndim(v) else np.full(n, float(v))
    s = dict(t=np.array(t, "int64"), lat=full(lat), lon=full(lon), sog=full(sog), cog=full(cog), status=full(status),
             vessel_type=full(70), length=full(200), draft=full(10))
    s["port"] = F.in_area(s["lat"], s["lon"], CFG["area"]["polygon"])
    return s


def trip(start, last, arrival=None, label="arrived", **k):
    return dict(trip_id=1, mmsi=1, set="train", start=start, last=last, arrival=arrival, label=label) | k


class Features(unittest.TestCase):
    def setUp(self):                                          # a message every 30 min, slowing down, going east
        self.s = ship([i * 30 * M for i in range(9)], [-3 + .1 * i for i in range(9)], [16, 16, 14, 14, 12, 12, 10, 10, 8])

    def at(self, hour, s=None, start=0):
        return {k: v[0] for k, v in F.ship_features(s or self.s, np.array([hour * H]), start, CFG).items()}

    def test_distance_speed_and_course(self):
        f = self.at(4)
        self.assertAlmostEqual(f["distance_km"], 2.2 * DEG, delta=0.5)
        self.assertEqual(f["speed"], 8)
        self.assertAlmostEqual(f["speed_avg_1h"], 9)          # 10 and 8
        self.assertAlmostEqual(f["speed_avg_3h"], (14 + 12 + 12 + 10 + 10 + 8) / 6)
        self.assertEqual((f["speed_change_1h"], f["speed_change_3h"]), (8 - 10, 8 - 14))
        self.assertAlmostEqual(f["course_off_port"], 0, delta=0.1)
        self.assertEqual((f["hour_of_day"], f["hours_since_message"], f["recently_left_port"]), (4, 0, 0))

    def test_course_away_and_across_north(self):
        self.assertAlmostEqual(F.degrees_off(0.5, -3.0, 270.0, [0.5, 0.5]), 180, delta=0.1)
        self.assertAlmostEqual(F.degrees_off(-3.0, 0.5, 350.0, [0.5, 0.5]), 10, delta=0.1)

    def test_missing_when_history_is_too_short(self):
        f = self.at(0)
        self.assertTrue(np.isnan(f["speed_change_1h"]) and np.isnan(f["speed_change_3h"]))

    def test_silence(self):
        f = self.at(7)                                        # last message was at 4 h
        self.assertEqual((f["hours_since_message"], f["speed"]), (3, 8))
        self.assertTrue(np.isnan(f["speed_avg_1h"]) and np.isnan(f["speed_change_1h"]))

    def test_hours_stopped(self):
        s = ship([0, H, 2 * H, 3 * H, 8 * H], [-2] * 5, [10, 0, 0, 10, 0])
        self.assertEqual(self.at(3, s)["hours_stopped"], 2)   # stopped from 1 h to 3 h
        self.assertEqual(self.at(9, s)["hours_stopped"], 3)
        s = ship([0, 5 * H], [-2, -2], [0, 0])
        self.assertEqual(self.at(5, s)["hours_stopped"], 1)   # a silent gap counts for 1 h at most

    def test_recently_left_port(self):
        s = ship([0, H, 60 * H], [0.5, -0.1, -0.5], [5, 5, 5])
        self.assertEqual([self.at(h, s)["recently_left_port"] for h in (1, 48, 60)], [1, 1, 0])

    def test_ships_waiting(self):
        ships = {1: ship([0, H, 2 * H], [-1, -.9, -.8], 5), 2: ship([0], [-.5], 0, status=1), 3: ship([H], [-.6], 0),
                 4: ship([0], [-.5], 9), 5: ship([0], [-9], 0), 6: ship([0], [.5], 0, status=5)}
        P = F.build_points(ships, [trip(0, 2 * H, label="did_not_arrive")], {"train": 5 * H}, CFG)
        self.assertEqual(P.ships_waiting.tolist(), [1, 2, 2, 2, 1])   # ship 2 goes stale after 3 h


class PointsAndTargets(unittest.TestCase):
    def test_arrival(self):
        s = ship([10 * M, 1 * H, 2 * H, 3 * H], [-.3, -.2, -.1, .1], 6)
        t = trip(10 * M, 2 * H, arrival=int(2.5 * H))
        h = F.point_hours(s, t, 100 * H, CFG)
        self.assertEqual((h / H).tolist(), [1, 2])            # whole hours, before entry only
        self.assertEqual([x.tolist() for x in F.targets(t, h, 48)], [[1, 1], [1.5, .5]])

    def test_points_continue_after_silence_for_every_ship(self):
        s = ship([0, H], [-3, -4], 6)
        self.assertEqual(len(F.point_hours(s, trip(0, H, label="did_not_arrive"), 100 * H, CFG)), 14)   # 0 to 13 h

    def test_points_stop_at_the_end_of_the_set(self):
        s = ship([i * H for i in range(20)], [-9] * 20, 6)
        self.assertEqual(F.point_hours(s, trip(0, 19 * H, arrival=30 * H), 10 * H, CFG).max(), 9 * H)

    def test_horizon_and_unknown(self):
        h = np.array([0, 10 * H])
        enters, left = F.targets(trip(0, 57 * H, arrival=58 * H), h, 48)
        self.assertEqual((enters.tolist(), np.isnan(left[0]), left[1]), ([0, 1], True, 48))
        enters, _ = F.targets(trip(0, 50 * H, label="unknown"), h, 48)
        self.assertEqual((enters[0], np.isnan(enters[1])), (0, True))   # still outside 48 h later = known no


class NoFuture(unittest.TestCase):
    """Rewriting, deleting or adding later messages must not change any earlier feature."""

    def tracks(self):
        r = np.random.default_rng(1)
        t = lambda: np.sort(r.choice(40 * H, 300, replace=False))
        return {m: ship(t(), -r.uniform(-.3, 3, 300), r.uniform(0, 12, 300), r.uniform(0, 360, 300), r.integers(0, 6, 300))
                for m in (1, 2, 3)}

    def features(self, ships, upto):
        P = F.build_points(ships, [trip(0, 40 * H, label="unknown", mmsi=m, trip_id=m) for m in ships], {"train": 40 * H}, CFG)
        return P.loc[P.time <= upto, ["trip_id", "time"] + F.FEATURES].reset_index(drop=True)

    def test_later_messages_never_matter(self):
        ships, r = self.tracks(), np.random.default_rng(2)
        for cut in (5 * H, 17 * H, 30 * H):
            want = self.features(ships, cut)
            self.assertGreater(len(want), 0)
            changed, removed = {}, {}
            for m, s in ships.items():
                late = s["t"] > cut
                changed[m] = {k: np.where(late, r.permutation(v) if k != "t" else v, v) for k, v in s.items()}
                removed[m] = {k: v[~late] for k, v in s.items()}
            pd.testing.assert_frame_equal(want, self.features(changed, cut), check_exact=True)
            pd.testing.assert_frame_equal(want, self.features(removed, cut), check_exact=True)

    def test_changing_the_past_is_noticed(self):              # shows that the test above can fail
        ships = self.tracks()
        want = self.features(ships, 17 * H)
        ships[1]["sog"] = ships[1]["sog"] + 1
        self.assertFalse(want.equals(self.features(ships, 17 * H)))


class Baselines(unittest.TestCase):
    def frame(self, **k):
        n = len(next(iter(k.values())))
        return pd.DataFrame(dict(trip_id=range(n), distance_km=[185.2] * n, speed=[10.0] * n, speed_avg_3h=[10.0] * n,
                                 course_off_port=[0.0] * n, enters_48h=[1.0] * n, hours_to_entry=[10.0] * n) | k)

    def test_time_predictions_and_slow_ships(self):
        med = B.band_medians(self.frame(hours_to_entry=[20.0, 30.0, 40.0]), CFG)
        p = B.time_predictions(self.frame(speed=[10.0, 0.0, np.nan, 1.1]), med, CFG)["distance / current speed"]
        self.assertEqual(np.round(p, 6).tolist(), [10, 30, 30, 48])   # normal, stopped, missing, capped

    def test_arrival_rule(self):
        d = self.frame(course_off_port=[10.0, 80.0, 80.0, np.nan], speed=[10.0, 10.0, 0.0, 10.0])
        self.assertEqual(B.arrival_rule(d, 500, 30, CFG).tolist(), [True, False, True, True])
        self.assertFalse(B.arrival_rule(d, 100, 30, CFG).any())

    def test_each_trip_counts_once(self):
        d = self.frame(trip_id=[1, 1, 1, 2], hours_to_entry=[10.0] * 4)
        s = B.scores(np.array([10.0, 10, 10, 14]), d)
        self.assertEqual((s["MAE"], s["within_1h"], s["within_3h"]), (2, 50, 50))
        p, r = B.precision_recall(np.array([True] * 4), np.array([True, True, True, False]), B.trip_weights(d))
        self.assertAlmostEqual(p, .5)
        self.assertAlmostEqual(r, 1)


if __name__ == "__main__":
    unittest.main()
