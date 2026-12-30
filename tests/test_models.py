"""Known answers for the model helpers. Uses made-up data only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import baselines as B
import evaluate as E
import train as T
from features import FEATURES
from trips import CFG


def points(trips=60, per_trip=10, seed=0):
    """Two trips per ship; time to entry is distance at 10 knots."""
    r, n = np.random.default_rng(seed), trips * per_trip
    trip = np.repeat(np.arange(trips), per_trip)
    d = pd.DataFrame({f: r.uniform(0, 1, n) for f in FEATURES}).assign(trip_id=trip, mmsi=trip // 2, speed=10.0,
                                                                        distance_km=r.uniform(10, 800, n))
    return d.assign(hours_to_entry=d.distance_km / 18.52, enters_48h=(d.distance_km < 400).astype(float))


class Training(unittest.TestCase):
    def test_every_ship_stays_in_one_fold(self):
        d = points()
        held = []
        for a, b in T.folds(d):
            self.assertFalse(set(d.mmsi.iloc[a]) & set(d.mmsi.iloc[b]))
            held += list(b)
        self.assertEqual(sorted(held), list(range(len(d))))

    def test_test_weeks_stay_closed(self):
        self.assertRaises(ValueError, T.load, "test")

    def test_answers_and_ids_are_not_inputs(self):
        self.assertFalse({"enters_48h", "hours_to_entry", "mmsi", "trip_id", "set", "time"} & set(T.INPUTS))

    def test_search_is_small_and_repeatable(self):
        for k in T.KINDS:
            s = T.draw_settings(k)
            self.assertLessEqual(len(s), 20)
            self.assertEqual(s, T.draw_settings(k))

    def test_same_seed_same_model(self):
        d = points()
        for k in T.KINDS:
            for task in ("time", "arrival"):
                s = T.draw_settings(k)[0]
                a, b = (T.predict(T.fit(k, task, s, d), task, d) for _ in range(2))
                np.testing.assert_allclose(a, b, rtol=1e-12)     # threads may add trees in another order

    def test_speed_estimate_input(self):
        x = T.inputs(points().head(2).assign(distance_km=185.2, speed=[10.0, 0.0]))
        np.testing.assert_allclose(x.speed_estimate, [10, 100], rtol=1e-5)

    def test_threshold(self):
        p, truth = np.array([.1, .2, .7, .8]), np.array([False, False, True, True])
        cut = T.best_threshold(p, truth, np.ones(4))
        self.assertEqual((p >= cut).tolist(), truth.tolist())

    def test_switch(self):
        d = points().head(2).assign(distance_km=[90.0, 600.0])
        near, far = B.switched(d, {b: 33.0 for b in B.bands(d, CFG).cat.categories}, 250, CFG)
        self.assertAlmostEqual(near, 90 / 18.52)
        self.assertEqual(far, 33)


    def test_settings_can_be_saved(self):                     # band edges and scores are numpy numbers
        d = points()
        saved = dict(medians=[[b.left, b.right, v] for b, v in B.band_medians(d, CFG).items()], score=np.float64(1.5))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "s.json"
            T.save_settings(saved, path)
            self.assertEqual(json.loads(path.read_text())["score"], 1.5)


class Evaluation(unittest.TestCase):
    def test_difference_and_interval(self):
        d = points()
        good, bad = d.hours_to_entry.to_numpy() + 1, d.hours_to_entry.to_numpy() + 3
        x, (lo, hi) = E.mae_difference(good, bad, d, 0)
        np.testing.assert_allclose([x, lo, hi], -2)
        noise = np.random.default_rng(0).normal(0, 1, len(d))
        x, (lo, hi) = E.mae_difference(d.hours_to_entry.to_numpy() + noise, d.hours_to_entry.to_numpy() - noise, d, 0)
        self.assertTrue(lo <= 0 <= hi)

    def test_ships_are_resampled_whole(self):
        d = points()
        draws, code = E.resample_ships(d, 0)
        self.assertEqual(draws.shape[1], d.mmsi.nunique())
        self.assertTrue((draws.sum(1) == d.mmsi.nunique()).all())
        self.assertTrue((pd.Series(code).groupby(d.mmsi).nunique() == 1).all())

    def test_precision_at_recall(self):
        p, truth = np.array([.9, .8, .7, .6]), np.array([True, False, True, False])
        self.assertAlmostEqual(E.precision_at_recall(p, truth, np.ones(4), .5), 1)
        self.assertAlmostEqual(E.precision_at_recall(p, truth, np.ones(4), 1), 2 / 3)


if __name__ == "__main__":
    unittest.main()
