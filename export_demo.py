"""Export trained linear and convolutional models for client-side inference."""
from pathlib import Path
import json
import joblib
import numpy as np
import torch
from prepare import TASKS, WORK

for task, labels in TASKS.items():
    scale, linear = joblib.load(WORK / f"{task}_Logistic regression.joblib").steps
    scale, linear = scale[1], linear[1]
    state = torch.load(WORK / f"{task}_cnn.pt", weights_only=True, map_location="cpu")
    parts, offsets = [], {}
    for name, tensor in state.items():
        if not name.endswith("num_batches_tracked"):
            arr = tensor.numpy().astype("<f4").ravel()
            offsets[name] = [sum(a.size for a in parts), arr.size]
            parts.append(arr)
    # Analytic shapes only. No patient rows are shipped in the browser demo.
    t = np.arange(187, dtype=float)
    examples = []
    for label, width, shift in [("Narrow peak", 2.0, 0), ("Broad peak", 6.0, 0),
                                ("Shifted peak", 3.0, 18), ("Double peak", 3.0, 0)]:
        signal = np.exp(-0.5*((t-35-shift)/width)**2)
        signal += 0.22*np.exp(-0.5*((t-76-shift)/11)**2)
        if label == "Double peak":
            signal += 0.65*np.exp(-0.5*((t-47)/3)**2)
        signal[t>135] = 0
        examples.append(dict(label=label, x=(signal/signal.max()).round(6).tolist()))
    model = dict(offsets=offsets, labels=labels, examples=examples,
                 mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                 coef=linear.coef_.tolist(), intercept=linear.intercept_.tolist())
    Path(f"docs/{task}.json").write_text(json.dumps(model,separators=(",",":")))
    np.concatenate(parts).tofile(f"docs/{task}.bin")
