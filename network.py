"""Train a compact 1-D CNN. Select checkpoints strictly on validation macro F1."""

import json
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score

from prepare import TASKS, WORK, REPORT, SEED


def build(classes):
    layers = []
    for ci, co, k in [(1, 16, 7), (16, 32, 5), (32, 64, 5), (64, 96, 3)]:
        layers += [
            nn.Conv1d(ci, co, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(co),
            nn.ReLU(),
            nn.MaxPool1d(2),
        ]
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(96 * 11, 96),
        nn.BatchNorm1d(96),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(96, classes),
    )


def tensor(x):
    return torch.from_numpy(x)[:, None, :]


@torch.no_grad()
def probs(net, x):
    net.eval()
    return torch.cat([net(b).softmax(1) for b in tensor(x).split(512)]).numpy()


def train(task, epochs, power):
    torch.manual_seed(SEED)
    data = np.load(WORK / f"{task}_train.npz")
    valid = np.load(WORK / f"{task}_validation.npz")
    x, y = tensor(data["x"]), torch.from_numpy(data["y"]).long()
    xv, yv = valid["x"], valid["y"]
    net = build(len(TASKS[task]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    counts = torch.bincount(y).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.max() / counts) ** power)
    best, history = -1, []
    start = time.perf_counter()
    label = f"{task}_cnn"
    for epoch in range(1, epochs + 1):
        net.train()
        loss_sum = 0.0
        for ix in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x[ix]), y[ix])
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(ix)
        p = probs(net, xv)
        score = float(f1_score(yv, p.argmax(1), average="macro"))
        history.append(
            dict(
                epoch=epoch,
                lr=opt.param_groups[0]["lr"],
                loss=loss_sum / len(y),
                macro_f1=score,
            )
        )
        sched.step()
        if score > best:
            best, best_epoch = score, epoch
            torch.save(net.state_dict(), WORK / f"{label}.pt")
            np.save(WORK / f"{label}.npy", p)
        meta = dict(
            family="CNN",
            id="cnn",
            score=best,
            seconds=time.perf_counter() - start,
            params=dict(
                epochs=epochs,
                best_epoch=best_epoch,
                weight_power=power,
                batch=256,
                lr=0.003,
                dropout=0.3,
                optimizer="AdamW",
                parameters=sum(q.numel() for q in net.parameters()),
            ),
            history=history,
        )
        (REPORT / f"{label}.json").write_text(json.dumps(meta, indent=2))
        print(task, epoch, round(score, 5), round(meta["seconds"], 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    train("mit", 20, 0.35)
    train("ptb", 28, 0.2)
