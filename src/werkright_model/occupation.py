"""Codes every job title to an ESCO occupation and its ISCO-08 unit group by the nearest ESCO label in a job
title encoder, and writes data/occupations.parquet (job id, ESCO uri, ISCO code, similarity).

uv run --no-sync python -m werkright_model.occupation [--encoder TechWolf/JobBERT-v3]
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


def clean(title: str) -> str:
    if not isinstance(title, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(GENDER_MARKERS, " ", title, flags=re.I)).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    esco = pd.read_parquet(args.data / "esco.parquet")
    esco = esco[esco.lang.isin(LANGUAGES)].drop_duplicates(["uri", "label"]).reset_index(drop=True)
    jobs = pd.read_parquet(args.data / "jobs.parquet", columns=["id", "title"])
    jobs["clean"] = jobs.title.map(clean)
    titles = jobs.clean.drop_duplicates().tolist()
    print(len(esco), "ESCO labels,", len(titles), "distinct titles of", len(jobs), "jobs")

    model = SentenceTransformer(args.encoder, device=device)
    enc = lambda texts: model.encode(texts, batch_size=512, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    # Half precision keeps the 300k label matrix and a batch of similarities inside 8 GB.
    labels = enc(esco.label.tolist()).half()
    best_idx, best_sim = [], []
    for i in range(0, len(titles), 1024):
        sims = enc(titles[i : i + 1024]).half() @ labels.T
        sim, idx = sims.max(dim=1)
        best_idx.append(idx.cpu().numpy())
        best_sim.append(sim.float().cpu().numpy())
    idx, sim = np.concatenate(best_idx), np.concatenate(best_sim)
    coded = pd.DataFrame({"clean": titles, "esco_uri": esco.uri.to_numpy()[idx], "esco_label": esco.label.to_numpy()[idx], "isco": esco.isco.to_numpy()[idx], "similarity": sim})
    out = jobs.merge(coded, on="clean", how="left")[["id", "esco_uri", "esco_label", "isco", "similarity"]]
    path = args.data / "occupations.parquet"
    out.to_parquet(path, index=False)
    print(path, len(out), "jobs coded, median similarity", round(float(np.median(sim)), 3))


if __name__ == "__main__":
    main()
