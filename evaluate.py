"""Score frozen decisions on the two held-out partitions. No search happens here."""

import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    roc_curve,
    precision_recall_curve,
)
from prepare import WORK, REPORT, TASKS, SEED
from predict import family_scores
from select_models import blend, adjust


def interval(cm, n=1000):
    # Row-level bootstrap of the joint true/predicted category counts.
    draws = np.random.default_rng(SEED).multinomial(
        cm.sum(), cm.ravel() / cm.sum(), size=n
    )
    mat = draws.reshape((n,) + cm.shape)
    f = 2 * mat.diagonal(axis1=1, axis2=2) / np.maximum(1, mat.sum(1) + mat.sum(2))
    return np.quantile(f.mean(axis=1), [0.025, 0.975]).tolist()


def curve(x, y):
    inds = np.unique(np.linspace(0, len(x) - 1, min(61, len(x)), dtype=int))
    return np.array([x[inds], y[inds]]).T.round(5).tolist()


def metrics(y, p, curves=False):
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid scores")
    p = p.astype(np.float64)
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    k = p.shape[1]
    cm = confusion_matrix(y, pred, labels=range(k))
    onehot = np.eye(k)[y]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(k), zero_division=0
    )
    per = []
    for i in range(k):
        fp = int(cm[:, i].sum() - cm[i, i])
        fn = int(support[i] - cm[i, i])
        tn = int(len(y) - support[i] - fp)
        a, b = onehot[:, i], p[:, i]
        stat = dict(
            precision=precision[i],
            recall=recall[i],
            f1=f1[i],
            specificity=tn / max(1, tn + fp),
            support=int(support[i]),
            tp=int(cm[i, i]),
            tn=tn,
            fp=fp,
            fn=fn,
            auc=roc_auc_score(a, b),
            ap=average_precision_score(a, b),
        )
        if curves:
            fpr, tpr, _ = roc_curve(a, b)
            pr, rc, _ = precision_recall_curve(a, b, drop_intermediate=True)
            stat.update(roc=curve(fpr, tpr), pr=curve(rc[::-1], pr[::-1]))
        per.append(stat)
    report = dict(
        accuracy=float((y == pred).mean()),
        balanced_accuracy=recall.mean(),
        macro_precision=precision.mean(),
        macro_recall=recall.mean(),
        macro_f1=f1.mean(),
        specificity=np.mean([row["specificity"] for row in per]),
        weighted_f1=np.average(f1, weights=support),
        mcc=matthews_corrcoef(y, pred),
        kappa=cohen_kappa_score(y, pred),
        log_loss=log_loss(y, p),
        brier=np.square(onehot - p).sum(axis=1).mean(),
        auc=np.mean([v["auc"] for v in per]),
        ap=np.mean([v["ap"] for v in per]),
    )
    return dict(
        metrics=report,
        cm=cm.tolist(),
        per_class=per,
        interval=interval(cm) if curves else [],
    )


def evaluate(task):
    plan = json.loads((REPORT / f"{task}_selection.json").read_text())
    stats = {}
    for part in ("validation", "test"):
        z = np.load(WORK / f"{task}_{part}.npz")
        x, y = z["x"], z["y"]
        predictions = {}
        for name in plan["families"]:
            if part == "validation":
                p = np.load(WORK / f"{task}_{'cnn' if name=='CNN' else name}.npy")
            else:
                p = family_scores(task, name, x)
            predictions[name] = p
        predictions["Selected"] = adjust(
            blend(predictions, plan["weights"]), plan["multipliers"]
        )
        for name, p in predictions.items():
            stats.setdefault(name, {})[part] = metrics(y, p, part == "test")
    assert (
        abs(
            stats["Selected"]["validation"]["metrics"]["macro_f1"]
            - plan["val_macro_f1"]
        )
        < 1e-7
    )
    (REPORT / f"{task}_scores.json").write_text(json.dumps(stats, allow_nan=False))
    rows = [
        dict(model=m, split=s, **d["metrics"])
        for m in stats
        for s, d in stats[m].items()
    ]
    pd.DataFrame(rows).to_csv(
        REPORT / f"{task}_metrics.csv", index=False, float_format="%.8f"
    )
    details = [
        dict(
            model=m,
            label=TASKS[task][i],
            **{k: v for k, v in d.items() if k not in ["roc", "pr"]},
        )
        for m in stats
        for i, d in enumerate(stats[m]["test"]["per_class"])
    ]
    pd.DataFrame(details).to_csv(
        REPORT / f"{task}_classes.csv", index=False, float_format="%.8f"
    )
    print(
        task,
        pd.DataFrame(rows)
        .query("split=='test'")[["model", "accuracy", "macro_f1", "auc", "ap"]]
        .to_string(index=False),
    )
    print("Selected", stats["Selected"]["test"]["cm"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    for task in TASKS:
        evaluate(task)
