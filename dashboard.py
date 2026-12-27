"""Render a portable, network-free dashboard from aggregate scores."""

import json
from pathlib import Path
from prepare import REPORT


def load(name):
    return json.loads((REPORT / f"{name}.json").read_text())


def render():
    out = {}
    for name, info in load("data").items():
        out[name] = dict(
            info=info,
            **{
                k: load(f"{name}_{k}") for k in ["scores", "selection", "cnn", "trials"]
            },
        )
    html = Path("dashboard.html").read_text(encoding="utf8")
    dest = Path("docs/index.html")
    dest.parent.mkdir(exist_ok=True)
    raw = json.dumps(out, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    dest.write_text(html.replace("/*RESULTS*/null", raw), encoding="utf8")


if __name__ == "__main__":
    render()
