"""Draw the README charts from saved results only (data/models/test.json and validation.json). Runs no model."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trips import ROOT

BLUE, GREY, INK, SOFT, GRID = "#257de0", "#a3a3a3", "#191919", "#666666", "#e7e7e7"
OUT = ROOT / "charts"
NAMES = dict(speed_estimate="Distance ÷ speed", distance_km="Distance to port area", course_off_port="Course vs port direction",
             speed="Current speed", length="Ship length", draft="Draft", recently_left_port="Recently left LA/LB",
             speed_avg_1h="Average speed, 1 h", status="Navigation status", hours_since_message="Hours since last message",
             speed_change_3h="Speed change, 3 h")


def style(ax, title, note):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=34, fontweight="bold")
    ax.text(0, 1.035, note, transform=ax.transAxes, fontsize=9.5, color=SOFT)
    ax.tick_params(colors=SOFT, length=0, labelsize=10)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def pairs(ax, labels, series, fmt):
    """Side-by-side bars, each labelled with its value."""
    for k, (name, values, colour) in enumerate(series):
        x = [i + (k - .5) * .38 for i in range(len(labels))]
        ax.bar(x, values, .35, color=colour, label=name)
        for a, v in zip(x, values):
            ax.annotate(fmt.format(v), (a, v), (0, 3), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.grid(axis="y", color=GRID, lw=.8)


def main():
    OUT.mkdir(exist_ok=True)
    test, val = (json.loads((ROOT / f"data/models/{n}.json").read_text()) for n in ("test", "validation"))

    pick = lambda m: [r["MAE"] for r in test["time_bands"] if r["method"] == m]
    bands = list(dict.fromkeys(r["band_km"] for r in test["time_bands"]))
    labels = [b.strip("[)").replace(", ", "–") for b in bands]
    labels[-1] = "700+"
    f, ax = plt.subplots(figsize=(8.5, 4.8))
    pairs(ax, labels, [("Baseline: training median", pick("training median by distance"), GREY), ("Random Forest", pick("Random Forest"), BLUE)], "{:.1f}")
    style(ax, "Average error in arrival time, by distance from port", "Mean absolute error in hours. Test weeks 7–8, only ships that entered within 48 hours. Lower is better.")
    ax.set_xlabel("Distance to the port area (km)", color=SOFT)
    ax.set_ylabel("Hours", color=SOFT)
    ax.set_ylim(0, 6.6)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    f.tight_layout()
    f.savefig(OUT / "error_by_distance.png", dpi=150)

    rule, model = (next(r for r in test["arrival"] if r["group"] == "all" and r["method"] == m) for m in ("course rule", "XGBoost"))
    f, ax = plt.subplots(figsize=(8.5, 4.4))
    pairs(ax, ["Precision\n(a “yes” is right)", "Recall\n(arrivals that got a “yes”)"],
          [("Baseline: course rule", [100 * rule[k] for k in ("precision", "recall")], GREY), ("XGBoost", [100 * model[k] for k in ("precision", "recall")], BLUE)], "{:.0f}%")
    style(ax, "Will the ship enter port within 48 hours?", "Test weeks 7–8, 716 trips. Every trip has equal weight. Higher is better.")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.legend(frameon=False, loc="upper left", fontsize=10, ncols=2)
    f.tight_layout()
    f.savefig(OUT / "arrival_precision_recall.png", dpi=150)

    f, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key, title, note, fmt in ((axes[0], "time XGBoost", "Hours until entry", "XGBoost. Average effect on the prediction, in hours.", "{:.1f}"),
                                      (axes[1], "arrival Random Forest", "Enters within 48 hours?", "Random Forest. Average effect, in % points.", "{:.1f}")):
        rows = val["shap"][key][:7][::-1]
        size = [r["mean_size"] * (100 if "arrival" in key else 1) for r in rows]
        ax.barh([NAMES[r["feature"]] for r in rows], size, .6, color=BLUE)
        for i, v in enumerate(size):
            ax.annotate(fmt.format(v), (v, i), (4, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
        style(ax, title, note)
        ax.set_xticks([])
        ax.set_xlim(0, max(size) * 1.12)
    f.tight_layout(w_pad=3)
    f.savefig(OUT / "shap_top_features.png", dpi=150)


if __name__ == "__main__":
    main()
