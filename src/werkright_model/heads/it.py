"""Whether a job is an IT job, from its title vector: a logistic regression on the production encoder's title
embedding, written as it.json into a release for the API's estimate pass.

uv run --no-sync python -m werkright_model.heads.it --labels <labels.tsv> [--out artifacts/pay]

The labels (columns title and label, IT, NO or BORDER) are titles from our ads judged by hand and by agents given one
written definition. They stay outside this repo like every export. The occupation codes are no IT filter: on these
labels IT by ISCO group reaches 81 percent precision and 51 percent recall, a title word rule 90 and 75.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from werkright_model.encoder import onnx_encode
from werkright_model.heads.occupation import clean

C = 2.0
# The cut where precision and recall on titles never seen balance near 0.93, see experiments/2026-12-19-it-jobs.md.
THRESHOLD = 0.6


def model() -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, default=Path("artifacts/encoder/model.int8.onnx"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/pay"))
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(args.labels.open(), delimiter="\t") if r["label"] in ("IT", "NO")]
    y = np.array([r["label"] == "IT" for r in rows])
    x = onnx_encode(args.encoder, [clean(r["title"]) for r in rows])
    prob = np.zeros(len(y))
    for fit, test in StratifiedKFold(5, shuffle=True, random_state=1).split(x, y):
        prob[test] = model().fit(x[fit], y[fit]).predict_proba(x[test])[:, 1]
    pred = prob >= THRESHOLD
    precision = float((pred & y).sum() / pred.sum())
    recall = float((pred & y).sum() / y.sum())
    print(f"{len(y)} titles, {y.sum()} IT, 5 fold: precision {precision:.3f} recall {recall:.3f} at {THRESHOLD}")
    final = model().fit(x, y)
    args.out.mkdir(parents=True, exist_ok=True)
    head = {
        "weights": final.coef_[0].tolist(),
        "bias": float(final.intercept_[0]),
        "threshold": THRESHOLD,
        "titles": len(y),
        "cross_validated": {"precision": precision, "recall": recall},
        # Rust checks it reproduces these probabilities from the same vectors before it uses the head.
        "cases": [{"title": rows[i]["title"], "probability": float(final.predict_proba(x[i : i + 1])[0, 1])} for i in range(0, len(rows), max(1, len(rows) // 20))],
    }
    (args.out / "it.json").write_text(json.dumps(head))
    print("written", args.out / "it.json")


if __name__ == "__main__":
    main()
