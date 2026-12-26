"""Иллюстрации обучения и отдельный причинный прогноз позиции на 0,2 с."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
def main():
    output, models = ROOT / "outputs", ROOT / "artifacts"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for kind in ("last", "mean", "gru"):
        history = json.loads((models / f"{kind}.history.json").read_text())
        curve = history["curve"]
        epochs = [r["epoch"] for r in curve]
        axes[0].plot(epochs, [r["train_loss"] for r in curve], label=kind)
        axes[1].plot(epochs, [r["validation_brier"] for r in curve], label=kind)
        best = curve[history["best_epoch"]-1]
        axes[1].scatter(best["epoch"], best["validation_brier"], s=35)
    for ax, label in zip(axes, ["Train BCE loss", "Validation Brier (lower is better)"]):
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)
    rows = json.loads((output / "gru" / "indoor_09.ball.json").read_text())
    r = next(r for r in rows if r["frame"] == 300)
    delta = 0.2
    predicted = [r["x"] + delta*r["vx"], r["y"] + delta*r["vy"]]
    comparison = min(rows, key=lambda a: abs(a["time_s"] - r["time_s"] - delta))
    result = dict(recording="indoor_09", state=r, horizon_s=delta,
                  predicted_xy=predicted, later_filtered_state=comparison,
                  distance_to_later_state_px=math.dist(predicted, [comparison["x"], comparison["y"]]),
                  note="Later filtered state is for retrospective comparison, not input or ground truth.")
    (output / "forecast_example.json").write_text(json.dumps(result, indent=2))
if __name__ == "__main__":
    main()
