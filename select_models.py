"""Choose model families, blend weights and class adjustments on validation data."""

import json
from itertools import combinations
import numpy as np
from prepare import REPORT, WORK, TASKS


def fast_f1(y, pred, k):
    cm = np.bincount(k * y + pred, minlength=k * k).reshape(k, k)
    return float(np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))))


def adjust(p, bias):
    q = p * np.asarray(bias)
    return q / q.sum(1, keepdims=True)


def blend(predictions, weights):
    return sum(predictions[name].astype(float) * w for name, w in weights.items())


def choose(task):
    trials = json.loads((REPORT / f"{task}_trials.json").read_text())
    net = json.loads((REPORT / f"{task}_cnn.json").read_text())
    if len(trials) != 12 or len(net["history"]) != net["params"]["epochs"]:
        raise RuntimeError("Wait until both training scripts complete")
    trials.append(net)
    winners = {}
    for trial in trials:
        family = trial["family"]
        if family not in winners or trial["score"] > winners[family]["score"]:
            winners[family] = trial
    y = np.load(WORK / f"{task}_validation.npz")["y"]
    k = len(TASKS[task])
    pred = {
        name: np.load(WORK / f"{task}_{'cnn' if name=='CNN' else name}.npy")
        for name in winners
    }
    for name, p in pred.items():
        assert abs(fast_f1(y, p.argmax(1), k) - winners[name]["score"]) < 1e-7
    # Restrict blending to the four strongest validation families.
    best = sorted(winners, key=lambda f: winners[f]["score"], reverse=True)[:4]
    choices = [{best[0]: 1.0}]
    for a, b in combinations(best, 2):
        for v in (0.25, 0.5, 0.75):
            choices.append({a: v, b: 1 - v})
    for n in (3, 4):
        choices.append({name: 1 / n for name in best[:n]})
    candidates = []
    for weights in choices:
        p = blend(pred, weights)
        candidates.append(dict(weights=weights, score=fast_f1(y, p.argmax(1), k)))
    opt = max(candidates, key=lambda a: a["score"])
    weights, score = opt["weights"], opt["score"]
    p = blend(pred, weights)
    bias = np.ones(k)
    history = []
    # Coordinate search on decision multipliers. First class remains the reference.
    for c in range(1, k):
        base = bias.copy()
        for value in (0.6, 0.8, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
            b = base.copy()
            b[c] = value
            f1 = fast_f1(y, adjust(p, b).argmax(1), k)
            history.append(dict(class_index=c, multiplier=value, score=f1))
            if f1 > score:
                bias, score = b, f1
    plan = dict(
        families={n: t["id"] for n, t in winners.items()},
        weights=weights,
        multipliers=bias.tolist(),
        val_macro_f1=score,
        blends=candidates,
        adjustments=history,
    )
    (REPORT / f"{task}_selection.json").write_text(json.dumps(plan, indent=2))
    print(task, weights, bias, score)


if __name__ == "__main__":
    for name in TASKS:
        choose(name)
