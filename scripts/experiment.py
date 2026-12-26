"""Воспроизводимый эксперимент: отсечение детекций с низкой confidence.

Порог выбирается по IDF1 на development; evaluation применяется только
после фиксации порога. Базовый DeepSORT и остальные параметры неизменны.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import motmetrics as mm
from project.common import ROOT, dump, stress_input
from players.people_io import load_manifest, load_clip, load_labels
from players.people_student import track_with_deepsort
from players.people_metrics import accumulator

FIELDS = ["idf1", "mota", "num_switches", "num_false_positives", "num_misses", "recall"]

def filtered(data, threshold):
    mask = data["confidence"] >= threshold
    return {k: v if k == "frames" else v[mask] for k, v in data.items()}

def score(clip, threshold, gaps=False):
    data = load_clip(ROOT / "players", clip)
    if gaps:
        data = stress_input(data)
    rows = track_with_deepsort(filtered(data, threshold), clip["fps"])
    visible = [r | {"tracks": [t for t in r["tracks"] if t["bbox"] is not None]} for r in rows]
    return accumulator(visible, load_labels(ROOT / "players", clip))

def metrics(accs):
    return mm.metrics.create().compute_many(
        accs, names=[str(i) for i in range(len(accs))], metrics=FIELDS,
        generate_overall=True).loc["OVERALL"].to_dict()

def main():
    clips = load_manifest(ROOT / "players")["clips"]
    dev = [c for c in clips if c["split"] == "development"]
    evaluation = [c for c in clips if c["split"] == "evaluation"]
    grid = [0.0, 0.25, 0.40, 0.50, 0.60, 0.70]
    results = {str(t): metrics([score(c, t) for c in dev]) for t in grid}
    selected = max(grid[1:], key=lambda t: results[str(t)]["idf1"])
    evaluation_results = {}
    for mode in ["normal", "gaps"]:
        evaluation_results[mode] = {
            "baseline": metrics([score(c, 0.0, mode=="gaps") for c in evaluation]),
            "filtered": metrics([score(c, selected, mode=="gaps") for c in evaluation])}
    result = dict(hypothesis="Confidence filtering may reduce low-quality detections and false positives",
                  selected_threshold=selected, development=results, evaluation=evaluation_results)
    dump(ROOT / "outputs" / "confidence_experiment.json", result)
    print(result)

if __name__ == "__main__":
    main()
