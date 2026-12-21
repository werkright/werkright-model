"""Job fields read from the ad: contract, working time, level, workplace and IT, one logistic regression per field on
hashed word and character n-grams of title and description plus the production title vector. Written as fields.json
and fields.bin into a release for the API's estimate pass, which replaces the word lists of the job rules.

uv run --no-sync python -m werkright_model.heads.fields --labels <dir> [--out artifacts/pay]

The labels (one JSON object per ad: id and the fields, IT and the rest as the labelling guide defines them) and the
ads they belong to (sample*.jsonl: id, title, employment_type, description) stay outside this repo. Each head says
unknown below a confidence chosen on held out folds so that at most MAX_WRONG (or the field's own limit) of the values
it sets are wrong.
"""

import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from werkright_model.encoder import onnx_encode
from werkright_model.heads.occupation import clean

BUCKETS = 1 << 18
TITLE_WEIGHT = 0.5
C = 8.0
MAX_WRONG = 0.10
# Level from the title alone was wrong 14 percent of the time and found 17 percent: at that error the head finds 66.
MAX_WRONG_BY_FIELD = {"seniority": 0.15}
FIELDS = ["contract", "working_time", "seniority", "workplace", "it", "field"]
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def fnv(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def grams(text: str, part: str):
    """Character 2 to 5 grams of each word padded with spaces, the words, and word pairs, tagged by part."""
    words = WORD.findall(text.lower())
    for w in words:
        p = f" {w} "
        for n in range(2, 6):
            for i in range(len(p) - n + 1):
                yield f"{part}c:{p[i:i + n]}"
        yield f"{part}w:{w}"
    for a, b in zip(words, words[1:]):
        yield f"{part}w:{a} {b}"


def hashed(title: str, text: str) -> dict[int, float]:
    counts: dict[int, int] = {}
    for g in [*grams(title, "t"), *grams(text, "d")]:
        k = fnv(g) % BUCKETS
        counts[k] = counts.get(k, 0) + 1
    vals = {k: 1.0 + math.log(c) for k, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
    return {k: v / norm for k, v in vals.items()}


def text_of(ad: dict) -> str:
    return f"{ad.get('employment_type') or ''}\n{ad['description']}"


def design(ads: list[dict], titles: np.ndarray) -> csr_matrix:
    data, cols, ptr = [], [], [0]
    for ad in ads:
        f = hashed(ad["title"], text_of(ad))
        cols.extend(f.keys())
        data.extend(f.values())
        ptr.append(len(cols))
    h = csr_matrix((np.array(data, dtype=np.float32), np.array(cols), np.array(ptr)), shape=(len(ads), BUCKETS))
    return hstack([h, csr_matrix(titles * TITLE_WEIGHT)]).tocsr()


def value(label: dict, field: str) -> str:
    v = label[field]
    return str(v).lower() if field == "it" else (v or "unknown")


def threshold(prob: np.ndarray, classes: np.ndarray, y: np.ndarray, max_wrong: float) -> tuple[float, float, float]:
    """The lowest confidence at which the values set are wrong at most max_wrong, with the share of stated values found."""
    best = classes[prob.argmax(1)]
    conf = prob.max(1)
    known = y != "unknown"
    for t in np.arange(0.0, 1.0, 0.01):
        pred = np.where((conf >= t) & (best != "unknown"), best, "unknown")
        said = pred != "unknown"
        wrong = float(np.mean(pred[said] != y[said])) if said.any() else 0.0
        if wrong <= max_wrong:
            return float(t), wrong, float(np.mean(pred[known] == y[known]))
    return 1.0, 0.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True, help="folder with sample*.jsonl and *labels*/ or *labels*.jsonl")
    ap.add_argument("--encoder", type=Path, default=Path("artifacts/encoder/model.int8.onnx"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/pay"))
    args = ap.parse_args()
    ads = {a["id"]: a for f in sorted(glob.glob(str(args.labels / "sample*.jsonl"))) for a in map(json.loads, open(f))}
    labels = {}
    # Each labelling round adds its fields to the ads it labelled (the job field was labelled apart from the rest).
    for f in sorted(glob.glob(str(args.labels / "*labels*/*.jsonl")) + glob.glob(str(args.labels / "*labels*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                labels.setdefault(r["id"], {}).update(r)
    ids = [i for i in ads if i in labels and all(f in labels[i] for f in FIELDS)]
    rows = [ads[i] for i in ids]
    titles = onnx_encode(args.encoder, [clean(a["title"]) for a in rows])
    x = design(rows, titles)
    print(f"{len(ids)} labelled ads")
    heads = {}
    for field in FIELDS:
        y = np.array([value(labels[i], field) for i in ids], dtype=object)
        vals, counts = np.unique(y, return_counts=True)
        keep = np.isin(y, vals[counts >= 10])
        xk, yk = x[keep], y[keep]
        model = lambda: LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        prob = np.zeros((len(yk), len(np.unique(yk))))
        for fit, test in StratifiedKFold(5, shuffle=True, random_state=1).split(np.zeros(len(yk)), yk):
            prob[test] = model().fit(xk[fit], yk[fit]).predict_proba(xk[test])
        classes = np.unique(yk)
        cut, wrong, found = threshold(prob, classes, yk, MAX_WRONG_BY_FIELD.get(field, MAX_WRONG))
        print(f"{field:13s} confidence from {cut:.2f}: wrong when set {wrong:.3f}, stated values found {found:.3f}")
        final = model().fit(xk, yk)
        heads[field] = {"classes": final.classes_.tolist(), "confidence": cut, "weights": final.coef_.astype(np.float32), "bias": final.intercept_.tolist(),
                        "held_out": {"wrong_when_set": wrong, "found": found, "ads": int(keep.sum())}}
    args.out.mkdir(parents=True, exist_ok=True)
    # One float16 matrix, the heads' rows stacked in FIELDS order, n-gram buckets then the title vector's dimensions.
    np.concatenate([heads[f]["weights"] for f in FIELDS]).astype(np.float16).tofile(args.out / "fields.bin")
    sample = rows[:: max(1, len(rows) // 20)]
    cases = []
    for ad, xs in zip(sample, design(sample, onnx_encode(args.encoder, [clean(a["title"]) for a in sample]))):
        cases.append({"title": ad["title"], "text": text_of(ad), "features": dict(zip(map(str, xs.indices[xs.indices < BUCKETS]), xs.data[xs.indices < BUCKETS].tolist()))})
    meta = {
        "buckets": BUCKETS, "title_weight": TITLE_WEIGHT, "fields": FIELDS,
        "heads": {f: {k: v for k, v in h.items() if k != "weights"} for f, h in heads.items()},
        # Rust checks its featurizer gives these buckets and values before it uses the heads.
        "cases": cases,
    }
    (args.out / "fields.json").write_text(json.dumps(meta))
    print("written", args.out / "fields.json", args.out / "fields.bin")


if __name__ == "__main__":
    main()
