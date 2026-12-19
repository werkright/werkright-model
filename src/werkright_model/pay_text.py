"""Pay a description states, where the job rules' pay words find none: every amount with a currency is a candidate,
a logistic regression on the text around it says whether it is this job's pay, a second one its period when no period
word follows the amount. Written as paytext.json and paytext.bin into a release for the API's estimate pass.

uv run --no-sync python -m werkright_model.pay_text --labels <dir> [--out artifacts/pay]

The labels hold the ads (sample*.jsonl) and the pay each states (labels*/: min, max, currency, period, the words).
The features are reproduced in the API (estimate/pay_text.rs) and checked there against the release's cases.
"""

import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from werkright_model.fields import fnv

BUCKETS = 1 << 16
C = 4.0
# Rules first, this only where they find none: at 0.85 it found 88 percent of stated pay, 93 percent of what it set
# right, on held out ads (experiments/2026-12-19-pay-text.md).
CONFIDENCE = 0.85
PERIODS = ["hour", "day", "month", "year"]
CUR = r"(?:€|EUR|Euro|£|GBP|CHF|Fr\.|\$|USD)"
NUM = r"\d{1,3}(?:[.,'’‘\u00a0 ]\d{3})+(?:[.,]\d{2}|[.,]-{1,2})?|\d{2,6}(?:[.,]\d{1,2}|[.,]-{1,2})?(?:\s?[kK]\b)?"
AMOUNT = re.compile(rf"(?P<c1>{CUR})\s?(?P<n1>{NUM})|(?P<n2>{NUM})\s?(?P<c2>{CUR})")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def value(raw: str) -> float | None:
    s = raw.strip()
    k = 1000.0 if s[-1:] in "kK" else 1.0
    s = s.rstrip("kK").strip().rstrip("-,.")
    m = re.match(r"^(.*?)(?:[.,](\d{1,2}))?$", s)
    whole = re.sub(r"\D", "", m.group(1))
    if not whole:
        return None
    return (float(whole) + (float("0." + m.group(2)) if m.group(2) else 0)) * k


def candidates(text: str, join: re.Pattern) -> list[tuple[int, int, float, float]]:
    """(start, end, low, high) in characters: amounts of at least 5, two joined by a dash or range word as one."""
    found = []
    for m in AMOUNT.finditer(text):
        v = value(m.group("n1") or m.group("n2"))
        if v and v >= 5:
            found.append((m.start(), m.end(), v))
    out, i = [], 0
    while i < len(found):
        a = found[i]
        if i + 1 < len(found) and join.match(text[a[1]:found[i + 1][0]]) and found[i + 1][2] >= a[2]:
            b = found[i + 1]
            out.append((a[0], b[1], a[2], b[2]))
            i += 2
        else:
            out.append((a[0], a[1], a[2], a[2]))
            i += 1
    return out


def features(text: str, start: int, end: int, low: float) -> list[int]:
    """Buckets of the words and 3 and 4 character grams of four windows around the amount, and its magnitude."""
    left, right = text[max(0, start - 80):start].lower(), text[end:end + 50].lower()
    grams = set()
    for part, s in (("l", left[-40:]), ("L", left), ("r", right[:20]), ("R", right)):
        for w in WORD.findall(s):
            grams.add(f"{part}w:{w}")
        for n in (3, 4):
            for i in range(len(s) - n + 1):
                grams.add(f"{part}c:{s[i:i + n]}")
    grams.add(f"mag:{int(math.log10(low))}")
    return sorted({fnv(g) % BUCKETS for g in grams})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--join", required=True, help="regex of what may stand between the two ends of a range")
    ap.add_argument("--out", type=Path, default=Path("artifacts/pay"))
    args = ap.parse_args()
    join = re.compile(args.join, re.I)
    ads = [json.loads(l) for f in sorted(glob.glob(str(args.labels / "sample*.jsonl"))) for l in open(f)]
    labels = {}
    for f in sorted(glob.glob(str(args.labels / "labels*/*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                labels[r["id"]] = r
    # Ads whose source states pay never reach this model.
    ads = [a for a in ads if a["id"] in labels and not a.get("source_pay")]
    rows, cols, y, period, groups = [], [], [], [], []
    for g, ad in enumerate(ads):
        pay = labels[ad["id"]]["pay"] or {}
        targets = [t for t in (pay.get("min"), pay.get("max")) if t]
        for start, end, low, high in candidates(ad["description"], join):
            idx = features(ad["description"], start, end, low)
            rows.extend([len(y)] * len(idx))
            cols.extend(idx)
            hit = any(abs(v / t - 1) < 0.01 for t in targets for v in (low, high))
            y.append(hit)
            period.append(pay.get("period") if hit else None)
            groups.append(g)
    x = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(y), BUCKETS))
    y = np.array(y)
    print(f"{len(ads)} ads, {len(y)} candidates, {int(y.sum())} are the job's pay")
    pay_model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(x, y)
    pos = np.flatnonzero(y)
    per = np.array([period[i] if period[i] in PERIODS else "year" for i in pos], dtype=object)
    period_model = LogisticRegression(C=C, max_iter=3000).fit(x[pos], per)
    args.out.mkdir(parents=True, exist_ok=True)
    np.concatenate([pay_model.coef_, period_model.coef_]).astype(np.float16).tofile(args.out / "paytext.bin")
    cases = []
    for ad in ads[:: max(1, len(ads) // 40)]:
        for start, end, low, high in candidates(ad["description"], join)[:2]:
            f = features(ad["description"], start, end, low)
            row = csr_matrix((np.ones(len(f), dtype=np.float32), ([0] * len(f), f)), shape=(1, BUCKETS))
            cases.append({"text": ad["description"], "start": start, "end": end, "low": low, "high": high, "buckets": f,
                          "probability": float(pay_model.predict_proba(row)[0, 1])})
    meta = {
        "buckets": BUCKETS, "confidence": CONFIDENCE, "join": args.join,
        "pay_bias": float(pay_model.intercept_[0]), "periods": period_model.classes_.tolist(), "period_bias": period_model.intercept_.tolist(),
        "candidates": len(y), "ads": len(ads), "cases": cases,
    }
    (args.out / "paytext.json").write_text(json.dumps(meta))
    print("written", args.out / "paytext.json", len(cases), "cases")


if __name__ == "__main__":
    main()
