"""The yearly pay model for employees, evaluated three ways and per country.

uv run --no-sync python -m werkright_model.paymodel [--model lightgbm|gpboost]

Target is log yearly pay in EUR, stated CHF and GBP pay converted at the release's fixed ECB rate (anchors.json fx). Features are the title embedding (frozen job title encoder, PCA), the occupation
code at one to three digits, country and NUTS regions, contract kind, seniority, working time, workplace, source
and asked years of experience. GPBoost keeps country, NUTS 2, ISCO 3 and company as grouped random effects instead
of plain categories, so small groups borrow from the whole and an unseen one falls back to zero.

Evaluations: whole companies held out, one country held out at a time, and forward in time. Ranges are split
conformal per country on a calibration slice of the training companies, borrowed from all countries where a country
has fewer than MIN_CALIBRATION ads.
"""

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit

from werkright_model.data import SEED
from werkright_model.occupation import clean

os.environ.setdefault("USE_HUB_KERNELS", "NO")
YEARLY_MIN, YEARLY_MAX = 8_000, 400_000
EMPLOYEE = {"permanent", "fixed_term", "temp_agency", "internship", "working_student", "apprenticeship"}
CATEGORIES = ["country", "nuts1", "nuts2", "isco1", "isco2", "isco3", "contract", "seniority", "working_time", "workplace", "source_kind"]
GROUPS = ["country", "nuts2", "isco3", "company_key"]
DIMS = 64
COVERAGE = 0.8
MIN_CALIBRATION = 200


def load(data: Path) -> pd.DataFrame:
    jobs = pd.read_parquet(data / "jobs.parquet")
    occ = pd.read_parquet(data / "occupations.parquet", columns=["id", "isco", "similarity"])
    df = jobs.merge(occ, on="id", how="left")
    freelance = df.freelance.astype(str).str.lower().isin(["t", "true"])
    # Pay outside the euro area counts in euros at the release's fixed reference rate, the API converts back.
    rates = {"EUR": 1.0, **json.loads((data / "anchors.json").read_text()).get("fx", {})}
    df["pay_yearly"] = df.pay_yearly * df.pay_currency.map(rates)
    df = df[df.pay_currency.isin(rates) & df.pay_yearly.between(YEARLY_MIN, YEARLY_MAX) & ~freelance]
    df = df[df.contract.isin(EMPLOYEE) | df.contract.isna()].copy()
    df = df.drop_duplicates(["title", "company", "pay_yearly"])
    df["y"] = np.log(df.pay_yearly)
    df["clean"] = df.title.map(clean)
    df["company_key"] = df.company.fillna("").str.lower().str.strip()
    nuts = df.nuts3.fillna("")
    df["nuts1"], df["nuts2"] = nuts.str[:3], nuts.str[:4]
    isco = df.isco.fillna("")
    df["isco1"], df["isco2"], df["isco3"] = isco.str[:1], isco.str[:2], isco.str[:3]
    for c in CATEGORIES:
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


def onnx_encode(path: Path, texts: list[str]) -> np.ndarray:
    """The exported encoder exactly as the API runs it, so training sees the same vectors as production."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path.parent)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    # One title per run: the int8 graph quantizes activations with one scale per batch, so a title's vector would
    # depend on its batch mates and their padding. Alone it is the same in training and in the API.
    out = []
    for text in texts:
        e = tok([text], truncation=True, max_length=64, return_tensors="np")
        out.append(session.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0])
    return np.concatenate(out)


def embed(df: pd.DataFrame, encoder: str, onnx: Path | None = None) -> np.ndarray:
    titles = df.clean.drop_duplicates()
    if onnx:
        vectors = onnx_encode(onnx, titles.tolist())
    else:
        model = SentenceTransformer(encoder, device="cuda" if __import__("torch").cuda.is_available() else "cpu")
        vectors = model.encode(titles.tolist(), batch_size=512, normalize_embeddings=True, show_progress_bar=False)
    lookup = dict(zip(titles, range(len(titles))))
    return vectors[df.clean.map(lookup).to_numpy(dtype=int)]


def anchor_features(part: pd.DataFrame, anchors: dict) -> pd.DataFrame:
    """Official wage levels as log features: the hourly gross wage of the job's NUTS 2 region (else NUTS 1, else
    country) and of its country, and the mean annual earnings of its ISCO major group in its country (else the
    country's mean, else the EU's group)."""
    levels, jobs = anchors["levels"], anchors["occupations"]
    country = part.country.map(lambda c: levels.get(c, np.nan))
    region = [levels.get(n2) or levels.get(n1) or levels.get(c) or np.nan for n2, n1, c in zip(part.nuts2, part.nuts1, part.country)]
    occupation = [jobs.get(c, {}).get(g or "*") or jobs.get(c, {}).get("*") or jobs["EU"].get(g or "*") or np.nan for c, g in zip(part.country, part.isco1)]
    return pd.DataFrame(
        {
            "wage_region": np.log(np.asarray(region, dtype=float)),
            "wage_country": np.log(country.to_numpy(dtype=float)),
            "wage_occupation": np.log(np.asarray(occupation, dtype=float)),
        },
        index=part.index,
    )


class Model:
    """One pay model: PCA of the title embedding, then LightGBM or GPBoost on top."""

    def __init__(self, kind: str, anchors: dict | None = None):
        self.kind = kind
        self.anchors = anchors

    def frame(self, part: pd.DataFrame, emb: np.ndarray, cats: list[str]) -> pd.DataFrame:
        x = pd.DataFrame(self.pca.transform(emb), index=part.index, columns=[f"e{i}" for i in range(DIMS)])
        x["experience_years"] = part.experience_years.astype(float)
        x["similarity"] = part.similarity.astype(float)
        if self.anchors:
            x = x.join(anchor_features(part, self.anchors))
        for c in cats:
            x[c] = pd.Categorical(part[c], categories=self.levels[c])
        return x

    @staticmethod
    def codes(x: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
        """Categories as integer codes: GPBoost's LightGBM fork mispredicted pandas categoricals (84 % median error)."""
        x = x.copy()
        for c in cats:
            x[c] = x[c].cat.codes
        return x

    def fit(self, part: pd.DataFrame, emb: np.ndarray) -> "Model":
        self.pca = PCA(DIMS, random_state=SEED).fit(emb)
        self.levels = {c: sorted(part[c].unique()) for c in CATEGORIES}
        params = dict(objective="regression_l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20, feature_fraction=0.6, verbose=-1)
        if self.kind == "lightgbm":
            self.booster = lgb.train(params, lgb.Dataset(self.frame(part, emb, CATEGORIES), part.y), 900)
            return self
        import gpboost as gpb

        cats = [c for c in CATEGORIES if c not in GROUPS]
        # Exact inversion: with thousands of companies GPBoost picks conjugate gradients, which diverged (NaN, or
        # 80 percent ranges 66 times wide and 82 percent median error).
        self.gp = gpb.GPModel(group_data=part[GROUPS].to_numpy(), likelihood="gaussian", matrix_inversion_method="cholesky")
        data = gpb.Dataset(self.codes(self.frame(part, emb, cats), cats), part.y.to_numpy(), categorical_feature=cats)
        self.booster = gpb.train(params={**params, "objective": "regression"}, train_set=data, gp_model=self.gp, num_boost_round=600)
        return self

    def predict(self, part: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
        if self.kind == "lightgbm":
            return self.booster.predict(self.frame(part, emb, CATEGORIES))
        cats = [c for c in CATEGORIES if c not in GROUPS]
        out = self.booster.predict(data=self.codes(self.frame(part, emb, cats), cats), group_data_pred=part[GROUPS].to_numpy(), predict_var=False, pred_latent=False)
        return np.asarray(out["response_mean"])


def calibrate(cal: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Half width of the central interval in log pay per country, split conformal, and `*` for all countries."""
    resid = np.abs(cal.y.to_numpy() - pred)
    level = lambda r: float(np.quantile(r, min(1.0, COVERAGE * (1 + 1 / len(r)))))
    widths = {"*": level(resid)}
    for country, idx in cal.groupby("country").indices.items():
        if len(idx) >= MIN_CALIBRATION:
            widths[country] = level(resid[idx])
    return widths


def report(name: str, test: pd.DataFrame, pred: np.ndarray, widths: dict[str, float] | None = None) -> None:
    real = test.pay_yearly.to_numpy()
    err = np.abs(np.exp(pred) - real) / real
    line = f"{name:34s} n {len(test):6d}  median error {np.median(err) * 100:5.1f}%  within 15% {np.mean(err < 0.15) * 100:5.1f}%"
    if widths:
        w = test.country.map(lambda c: widths.get(c, widths["*"])).to_numpy()
        inside = np.abs(test.y.to_numpy() - pred) <= w
        line += f"  80% band covers {inside.mean() * 100:5.1f}%, width x{np.median(np.exp(2 * w)):.2f}"
    print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--model", default="lightgbm", choices=["lightgbm", "gpboost"])
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    ap.add_argument("--onnx", type=Path, help="embed with this exported encoder instead, as production does")
    ap.add_argument("--only", default="", help="run only these evaluations, for example 1")
    ap.add_argument("--anchors", action="store_true", help="add the official wage levels of data/anchors.json as features")
    args = ap.parse_args()
    anchors = json.loads((args.data / "anchors.json").read_text()) if args.anchors else None
    df = load(args.data)
    emb = embed(df, args.encoder, args.onnx)
    print(f"{len(df)} ads with stated yearly EUR pay, model {args.model}")
    print(df.country.value_counts().head(8).to_dict())

    # 1. Whole companies held out, a calibration slice of the training companies for the ranges.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(split.split(df, groups=df.company_key))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    fi, ca = next(inner.split(df.iloc[tr], groups=df.company_key.iloc[tr]))
    fit, cal, test = df.iloc[tr].iloc[fi], df.iloc[tr].iloc[ca], df.iloc[te]
    model = Model(args.model, anchors).fit(fit, emb[fit.index])
    widths = calibrate(cal, model.predict(cal, emb[cal.index]))
    pred = model.predict(test, emb[test.index])
    print("1. companies held out")
    report("all", test, pred, widths)
    for country in ["DE", "AT", "CH", "NL", "FR"]:
        m = (test.country == country).to_numpy()
        if m.sum() >= 30:
            report(f"  {country}", test[m], pred[m], widths)

    if args.only and "2" not in args.only:
        return
    # 2. One country held out at a time, the model has never seen an ad from it.
    print("2. country held out")
    for country in ["AT", "CH", "NL", "FR", "DE"]:
        held = df.country == country
        if held.sum() < 100:
            continue
        rest = df[~held]
        m = Model(args.model, anchors).fit(rest, emb[rest.index])
        part = df[held]
        report(f"  {country} unseen", part, m.predict(part, emb[part.index]))

    # 3. Forward in time: train on ads posted before the last 30 days, test on the newer ones. The posting date, not
    # when we first saw an ad: crawling started in December 2026, the posting dates go back months.
    posted = pd.to_datetime(df.posted_at, utc=True, errors="coerce")
    cutoff = posted.max() - pd.Timedelta(days=30)
    old, new = df[posted < cutoff], df[posted >= cutoff]
    if len(old) > 1000 and len(new) > 300:
        m = Model(args.model, anchors).fit(old, emb[old.index])
        print("3. forward in time")
        report("  newest 30 days", new, m.predict(new, emb[new.index]))


if __name__ == "__main__":
    main()
