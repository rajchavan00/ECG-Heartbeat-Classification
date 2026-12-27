"""Download the four source files and freeze non-overlapping waveform splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TASKS = {"mit": ["N", "S", "V", "F", "Q"], "ptb": ["Normal", "Abnormal"]}
WORK = Path("work")
REPORT = Path("reports")


def read(path, classes):
    frame = pd.read_csv(path, header=None, dtype=np.float32)
    if frame.shape[1] != 188:
        raise ValueError(f"{path}: expected 187 samples and one label")
    arr = frame.to_numpy()
    if not np.isfinite(arr).all() or not np.isin(arr[:, -1], range(classes)).all():
        raise ValueError(f"{path}: invalid label or non-finite value")
    return arr[:, :-1].copy(), arr[:, -1].astype(np.int32)


def keys(x):
    return pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()


def deduplicate(x, y):
    tab = pd.DataFrame({"key": keys(x), "y": y})
    conflict = tab.groupby("key").y.transform("nunique").gt(1)
    keep = ~conflict & ~tab.key.duplicated()
    return (
        x[keep],
        y[keep],
        dict(
            duplicate_rows=int((~keep & ~conflict).sum()),
            conflicting_rows=int(conflict.sum()),
        ),
    )


def split(x, y):
    return train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=y)


def prepare(root):
    WORK.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    audit = {}
    for name, labels in TASKS.items():
        files = (
            ["mitbih_train", "mitbih_test"]
            if name == "mit"
            else ["ptbdb_normal", "ptbdb_abnormal"]
        )
        paths = [root / (stem + ".csv") for stem in files]
        pairs = [read(p, len(labels)) for p in paths]
        info = dict(
            labels=labels,
            source_rows=[len(y) for x, y in pairs],
            files={
                p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
                for p in paths
            },
            features=187,
            nonfinite=0,
            overlap_removed=0,
        )
        if name == "mit":
            (x, y), (xt, yt) = pairs
            x, y, counts = deduplicate(x, y)
            # Preserve the entire published holdout. Exclude matching training rows.
            overlap = np.isin(keys(x), keys(xt))
            info["overlap_removed"] = int(overlap.sum())
            x, y = x[~overlap], y[~overlap]
        else:
            x, y = (np.concatenate(a) for a in zip(*pairs))
            x, y, counts = deduplicate(x, y)
            x, xt, y, yt = split(x, y)
        x, xv, y, yv = split(x, y)
        info.update(counts)
        seen = set()
        for part, a, b in [("train", x, y), ("validation", xv, yv), ("test", xt, yt)]:
            ids = set(keys(a))
            if seen.intersection(ids):
                raise ValueError("Identical waveforms across splits")
            seen.update(ids)
            np.savez(WORK / f"{name}_{part}.npz", x=a, y=b)
            info[part] = np.bincount(b, minlength=len(labels)).tolist()
            info[part + "_repeats"] = len(a) - len(ids)
        audit[name] = info
        print(name, info, flush=True)
    (REPORT / "data.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, help="Folder containing the four original CSV files"
    )
    args = parser.parse_args()
    if args.data is None:
        import kagglehub

        args.data = Path(kagglehub.dataset_download("shayanfazeli/heartbeat"))
    prepare(args.data)
