"""Codes every job title to an ESCO occupation and its ISCO-08 unit group by the nearest ESCO label in a job
title encoder, and writes data/occupations.parquet (job id, ESCO uri, ISCO code, similarity).

uv run --no-sync python -m werkright_model.heads.occupation [--encoder TechWolf/JobBERT-v3]
Coding from ad text is noisy at four digits (about 72 to 74 percent in published work), so models use the code as
a feature and group it at two or three digits, never as truth.
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from werkright_model.data import GENDER_MARKERS

os.environ.setdefault("USE_HUB_KERNELS", "NO")
# Languages of the markets we cover first, every ESCO label in them is a match target.
LANGUAGES = ["de", "en", "fr", "nl", "it", "es", "pl", "pt", "sv", "da", "cs"]
# Matching across languages sent German vocational titles to English labels of other occupations ("Fachkraft für
# Lagerlogistik" to "trainee logistics manager"), so a job is matched only against the labels of its market's
# language: German in these countries, English everywhere else.
GERMAN = {"DE", "AT", "CH", "LI"}


def label_language(country: str) -> str:
    return "de" if country in GERMAN else "en"


def clean(title: str) -> str:
    if not isinstance(title, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(GENDER_MARKERS, " ", title, flags=re.I)).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    ap.add_argument("--all-languages", action="store_true", help="match against every label, as before 2026-12-18, to compare")
    ap.add_argument("--out", type=Path, help="default data/occupations.parquet")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    esco = pd.read_parquet(args.data / "esco.parquet")
    esco = esco[esco.lang.isin(LANGUAGES)].drop_duplicates(["uri", "label"]).reset_index(drop=True)
    jobs = pd.read_parquet(args.data / "jobs.parquet", columns=["id", "title", "country"])
    jobs["clean"] = jobs.title.map(clean)
    jobs["lang"] = "*" if args.all_languages else jobs.country.fillna("").map(label_language)
    model = SentenceTransformer(args.encoder, device=device)
    enc = lambda texts: model.encode(texts, batch_size=512, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    coded = []
    for lang, group in jobs.groupby("lang"):
        targets = esco if lang == "*" else esco[esco.lang == lang].reset_index(drop=True)
        titles = group.clean.drop_duplicates().tolist()
        print(len(targets), "ESCO labels,", len(titles), "distinct titles of", len(group), "jobs, labels", lang)
        # Half precision keeps the 300k label matrix and a batch of similarities inside 8 GB.
        labels = enc(targets.label.tolist()).half()
        best_idx, best_sim = [], []
        for i in range(0, len(titles), 1024):
            sims = enc(titles[i : i + 1024]).half() @ labels.T
            sim, idx = sims.max(dim=1)
            best_idx.append(idx.cpu().numpy())
            best_sim.append(sim.float().cpu().numpy())
        idx, sim = np.concatenate(best_idx), np.concatenate(best_sim)
        coded.append(pd.DataFrame({"lang": lang, "clean": titles, "esco_uri": targets.uri.to_numpy()[idx], "esco_label": targets.label.to_numpy()[idx], "isco": targets.isco.to_numpy()[idx], "similarity": sim}))
    out = jobs.merge(pd.concat(coded), on=["lang", "clean"], how="left")[["id", "esco_uri", "esco_label", "isco", "similarity"]]
    sim = out.similarity.dropna().to_numpy()
    path = args.out or args.data / "occupations.parquet"
    out.to_parquet(path, index=False)
    print(path, len(out), "jobs coded, median similarity", round(float(np.median(sim)), 3))


if __name__ == "__main__":
    main()
