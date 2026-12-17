"""Baselines every new model has to beat: medians, title TF-IDF, frozen embeddings with kNN and LightGBM.

uv run python -m werkright_model.baselines [--data data] [--encoder TechWolf/JobBERT-v3]
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from werkright_model.data import by_company, load
from werkright_model.metrics import report

CATEGORIES = ["country", "source_id", "workplace"]
SENIOR = r"senior|lead|head|principal|leitung|leiter"
JUNIOR = r"junior|trainee|werkstudent|praktik|intern|azubi|ausbildung"


def features(part: pd.DataFrame, emb: np.ndarray, all_rows: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(emb, index=part.index, columns=[f"e{i}" for i in range(emb.shape[1])])
    for c in CATEGORIES:
        x[c] = pd.Categorical(part[c], categories=sorted(all_rows[c].unique()))
    x["senior"] = part.clean.str.contains(SENIOR, case=False).astype(int)
    x["junior"] = part.clean.str.contains(JUNIOR, case=False).astype(int)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    df = load(args.data)
    s = by_company(df)
    train, test = s.train, s.test
    print(f"ads {len(df)}  train {len(train)}  test {len(test)}, companies held out")

    report("global median", test, np.full(len(test), train.y.median()))
    per_country = train.groupby("country").y.median()
    report("median per country", test, test.country.map(per_country).fillna(train.y.median()).to_numpy())

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    ridge = Ridge(alpha=1.0).fit(tfidf.fit_transform(train.clean), train.y - train.y.mean())
    report("title TF-IDF + ridge", test, ridge.predict(tfidf.transform(test.clean)) + train.y.mean())

    model = SentenceTransformer(args.encoder, device=args.device)
    et = model.encode(train.clean.tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    es = model.encode(test.clean.tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    _, idx = NearestNeighbors(n_neighbors=25, metric="cosine").fit(et).kneighbors(es)
    report("frozen encoder, median of 25 nearest titles", test, np.median(train.y.to_numpy()[idx], axis=1))

    params = dict(objective="regression_l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=20, feature_fraction=0.5, verbose=-1)
    none = np.zeros((0, 0))
    fields = lgb.train(params, lgb.Dataset(features(train, none.reshape(len(train), 0), df), train.y), 600)
    report("LightGBM on fields and seniority words", test, fields.predict(features(test, none.reshape(len(test), 0), df)))
    full = lgb.train(params, lgb.Dataset(features(train, et, df), train.y), 800)
    report("LightGBM on fields + frozen encoder", test, full.predict(features(test, es, df)), per_country=True)


if __name__ == "__main__":
    main()
