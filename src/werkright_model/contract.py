"""Contract type from the ad's text, for job board ads that state none, evaluated on held out companies.

uv run --no-sync python -m werkright_model.contract

Labels are job board ads whose contract the job rules read from the stated type, the title or the description (not
from the source's prior or from a stated working time alone). TF-IDF over title and description, then logistic
regression. Reports accuracy against always answering the most common kind, accuracy above confidence thresholds,
and how many of the ads without a contract the model would label at 90 percent confidence.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from werkright_model.data import SEED

LABELLED_FROM = ["stated", "title", "description"]


def text(df: pd.DataFrame) -> pd.Series:
    return df.title.fillna("") + " \n " + df.description.fillna("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    args = ap.parse_args()
    jobs = pd.read_parquet(args.data / "jobs.parquet", columns=["id", "source_kind", "title", "company", "contract", "contract_from", "description"])
    boards = jobs[jobs.source_kind == "job-board"]
    print("job board ads by origin of the contract", boards.contract_from.value_counts(dropna=False).to_dict())
    labelled = boards[boards.contract.notna() & boards.contract_from.isin(LABELLED_FROM)]
    print(len(labelled), "labelled", labelled.contract.value_counts(normalize=True).round(3).to_dict())

    company = labelled.company.fillna("").str.lower()
    groups = company.where(company != "", "ad:" + labelled.id.astype(str))
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(labelled, groups=groups))
    train, test = labelled.iloc[tr], labelled.iloc[te]
    vectorizer = TfidfVectorizer(min_df=3, max_features=200_000, ngram_range=(1, 2), sublinear_tf=True)
    model = LogisticRegression(max_iter=2000, C=4).fit(vectorizer.fit_transform(text(train)), train.contract)

    proba = model.predict_proba(vectorizer.transform(text(test)))
    pred, confidence, truth = model.classes_[proba.argmax(1)], proba.max(1), test.contract.to_numpy()
    common = train.contract.mode()[0]
    print(f"always {common}: {(truth == common).mean():.3f}, classifier: {(pred == truth).mean():.3f}")
    for threshold in [0.8, 0.9, 0.95]:
        sure = confidence >= threshold
        print(f"  confidence {threshold}: covers {sure.mean():.2f} of ads, accuracy {(pred[sure] == truth[sure]).mean():.3f}")

    unknown = boards[boards.contract.isna()]
    proba = model.predict_proba(vectorizer.transform(text(unknown)))
    sure = proba.max(1) >= 0.9
    print(len(unknown), "without a contract, labelled at 0.9:", sure.sum(), pd.Series(model.classes_[proba.argmax(1)][sure]).value_counts().to_dict())


if __name__ == "__main__":
    main()
