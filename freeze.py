"""Record exactly what will be tested, before the test weeks are opened. Writes freeze.json once."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

from trips import ROOT

PATH = ROOT / "freeze.json"
FILES = ["data/models/time_random_forest.joblib", "data/models/arrival_xgboost.joblib", "data/models/settings.json",
         "data/trips.csv", "data/clean.parquet", "data/points.parquet", "config.toml", "trips.py", "baselines.py", "train.py", "evaluate.py"]


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def changed():
    """Frozen files that no longer match the record."""
    return [n for n, h in json.loads(PATH.read_text())["sha256"].items() if digest(n) != h]


if __name__ == "__main__":
    if PATH.exists() or (ROOT / "data/points_test.parquet").exists():
        sys.exit("STOP: already frozen, or the test weeks were already opened")
    s = json.loads((ROOT / "data/models/settings.json").read_text())
    pick = {k: s["models"][k]["settings"] for k in ("time_random_forest", "arrival_xgboost")}
    PATH.write_text(json.dumps(dict(
        frozen_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip(),
        time_model="Random Forest", arrival_model="XGBoost", settings=pick,
        arrival_threshold=s["models"]["arrival_xgboost"]["threshold"],
        main_baselines=dict(time="training median by distance", arrival=dict(rule="distance and course", km=s["rule"][0], degrees=s["rule"][1])),
        also_shown=dict(time="speed near, median far", switch_km=s["switch_km"]),
        test_weeks=[7, 8], sha256={n: digest(n) for n in FILES}), indent=1))
    print(PATH.read_text())
