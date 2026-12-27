"""Offline benchmark prediction on already segmented, 187-sample rows."""

from pathlib import Path
import json
import numpy as np
import joblib
import torch

from prepare import WORK, REPORT, TASKS
from network import build, probs
from select_models import blend, adjust


def family_scores(task, name, x, folder=WORK):
    if name == "CNN":
        model = build(len(TASKS[task]))
        model.load_state_dict(
            torch.load(folder / f"{task}_cnn.pt", map_location="cpu", weights_only=True)
        )
        return probs(model, x)
    model = joblib.load(folder / f"{task}_{name}.joblib")
    if name == "LightGBM":
        return model.predict_proba(x, validate_features=False)
    return model.predict_proba(x)


def predict(task, x, folder=WORK):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 187 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 187 waveform samples, without labels")
    plan = json.loads((REPORT / f"{task}_selection.json").read_text())
    scores = {n: family_scores(task, n, x, folder) for n in plan["weights"]}
    return adjust(blend(scores, plan["weights"]), plan["multipliers"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument(
        "features", type=Path, help="Headerless, unlabelled benchmark CSV"
    )
    parser.add_argument("--folder", type=Path, default=WORK)
    args = parser.parse_args()
    torch.set_num_threads(4)
    p = predict(
        args.task, np.loadtxt(args.features, delimiter=",", ndmin=2), args.folder
    )
    print("label," + ",".join(TASKS[args.task]))
    for row in p:
        print(TASKS[args.task][row.argmax()] + "," + ",".join(f"{v:.6f}" for v in row))
