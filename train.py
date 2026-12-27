"""Tune tree and linear models on a fixed validation set, without opening the test set."""

import json
import time
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from prepare import WORK, REPORT, SEED, TASKS


def candidates():
    common = dict(random_state=SEED, n_jobs=4)
    yield "Majority", "base", DummyClassifier(strategy="most_frequent")
    for i, (c, w) in enumerate([(0.1, None), (1.0, "balanced")]):
        yield "Logistic regression", f"lr{i}", make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, class_weight=w, max_iter=700, tol=0.0003),
        )
    for i, (n, weight) in enumerate([(100, None), (200, "balanced")]):
        yield "Extra Trees", f"et{i}", ExtraTreesClassifier(
            n_estimators=n, class_weight=weight, **common
        )
    for i, (n, w) in enumerate([(80, None), (140, "balanced_subsample")]):
        yield "Random forest", f"rf{i}", RandomForestClassifier(
            n_estimators=n, class_weight=w, **common
        )
    for i, (n, leaves, lr, w) in enumerate(
        [(100, 31, 0.10, None), (180, 47, 0.075, None), (160, 31, 0.07, "balanced")]
    ):
        yield "LightGBM", f"lgb{i}", LGBMClassifier(
            n_estimators=n,
            num_leaves=leaves,
            learning_rate=lr,
            class_weight=w,
            max_bin=63,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            **common,
        )
    for i, (n, d, lr) in enumerate([(100, 5, 0.15), (160, 7, 0.1)]):
        yield "XGBoost", f"xgb{i}", XGBClassifier(
            n_estimators=n,
            max_depth=d,
            learning_rate=lr,
            tree_method="hist",
            max_bin=64,
            subsample=0.9,
            colsample_bytree=0.65,
            **common,
        )


def fit(task):
    a = np.load(WORK / f"{task}_train.npz")
    b = np.load(WORK / f"{task}_validation.npz")
    x, y, xv, yv = a["x"], a["y"], b["x"], b["y"]
    trials, top = [], {}
    for family, key, model in candidates():
        start = time.perf_counter()
        model.fit(x, y)
        p = model.predict_proba(xv)
        score = float(f1_score(yv, p.argmax(1), average="macro"))
        params = model[-1].get_params() if key.startswith("lr") else model.get_params()
        row = dict(
            family=family,
            id=key,
            score=score,
            seconds=time.perf_counter() - start,
            params={
                k: ("NaN" if isinstance(v, float) and np.isnan(v) else v)
                for k, v in params.items()
                if v is not None
            },
        )
        trials.append(row)
        print(task, key, round(score, 5), round(row["seconds"], 1), flush=True)
        if score > top.get(family, -1):
            top[family] = score
            joblib.dump(model, WORK / f"{task}_{family}.joblib", compress=1)
            np.save(WORK / f"{task}_{family}.npy", p)
        (REPORT / f"{task}_trials.json").write_text(
            json.dumps(trials, indent=2, default=str, allow_nan=False)
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        for task in TASKS:
            fit(task)
