"""Pay of the nearest training titles as features for the pay model.

The reference set is every training ad of a release, its unit title vector projected by a PCA fitted on those vectors
to DIMS numbers and normalized again, stored as float16 next to its log pay and country. A job looks up the K most
similar reference titles by cosine (ties go to the lower row), the API repeats the same lookup in Rust.

The features knn20 and knn5 are the median log pay of the K and K_SMALL nearest, knn_w their softmax(SCALE * cosine)
weighted mean, knn_top the best cosine, knn_country the median of the K nearest of the job's own country, NaN when the
reference holds fewer than MIN_COUNTRY_ROWS ads of it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from werkright_model.data import SEED

K, K_SMALL, SCALE, DIMS, MIN_COUNTRY_ROWS = 20, 5, 20, 256, 20
NAMES = ["knn20", "knn5", "knn_w", "knn_top", "knn_country"]
FOLDS = 5
BATCH = 512


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Reference:
    def __init__(self, emb: np.ndarray, part: pd.DataFrame):
        pca = PCA(DIMS, random_state=SEED).fit(unit(emb))
        self.mean = pca.mean_.astype(np.float32)
        self.projection = np.ascontiguousarray(pca.components_.T, dtype=np.float32)
        self.vectors = self.project(emb).astype(np.float16)
        self.y = part.y.to_numpy(dtype=np.float32)
        self.countries = sorted(part.country.unique())
        if len(self.countries) > 256:
            raise ValueError(f"{len(self.countries)} countries do not fit knn_country.u8")
        self.country = part.country.map({c: i for i, c in enumerate(self.countries)}).to_numpy(dtype=np.uint8)

    def project(self, emb: np.ndarray) -> np.ndarray:
        return unit((unit(emb) - self.mean) @ self.projection)

    def features(self, emb: np.ndarray, country: pd.Series, rows: np.ndarray | None = None) -> np.ndarray:
        """The five features per query, against the reference rows `rows` (all when None)."""
        rows = np.arange(len(self.y)) if rows is None else np.sort(rows)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ref = torch.from_numpy(self.vectors[rows].astype(np.float32)).to(device)
        ys = torch.from_numpy(self.y[rows]).to(device)
        ref_country = torch.from_numpy(self.country[rows].astype(np.int64)).to(device)
        counts = np.bincount(self.country[rows], minlength=len(self.countries))
        code = {c: i for i, c in enumerate(self.countries)}
        q_country = np.array([code[c] if c in code and counts[code[c]] >= MIN_COUNTRY_ROWS else -1 for c in country], dtype=np.int64)
        query = self.project(emb)
        out = np.full((len(query), len(NAMES)), np.nan)
        for i in range(0, len(query), BATCH):
            q = torch.from_numpy(query[i : i + BATCH]).to(device)
            sims = q @ ref.T
            # A stable sort keeps equal cosines (the same title at several employers) in row order.
            v, ix = torch.sort(sims, dim=1, descending=True, stable=True)
            v, yy = v[:, :K], ys[ix[:, :K]]
            # torch.median takes the lower of the two middle values for an even count, Rust does the same.
            out[i : i + BATCH, 0] = yy.median(1).values.cpu().numpy()
            out[i : i + BATCH, 1] = yy[:, :K_SMALL].median(1).values.cpu().numpy()
            out[i : i + BATCH, 2] = (torch.softmax(SCALE * v, 1) * yy).sum(1).cpu().numpy()
            out[i : i + BATCH, 3] = v[:, 0].cpu().numpy()
            qc = torch.from_numpy(q_country[i : i + BATCH]).to(device)
            has = (qc >= 0).cpu().numpy()
            if has.any():
                own = sims.masked_fill(ref_country[None, :] != qc[:, None], -torch.inf)
                _, cx = torch.sort(own, dim=1, descending=True, stable=True)
                med = ys[cx[:, :K]].median(1).values.cpu().numpy()
                out[i : i + BATCH, 4] = np.where(has, med, np.nan)
        return out

    def out_of_fold(self, emb: np.ndarray, part: pd.DataFrame) -> np.ndarray:
        """Features of the reference's own rows, each company fold against the other folds only."""
        out = np.zeros((len(part), len(NAMES)))
        for rest, fold in GroupKFold(FOLDS).split(part, groups=part.company_key):
            out[fold] = self.features(emb[fold], part.country.iloc[fold], rest)
        return out

    def write(self, out: Path) -> dict:
        self.vectors.astype("<f2").tofile(out / "knn_vectors.f16")
        self.y.astype("<f4").tofile(out / "knn_y.f32")
        self.country.tofile(out / "knn_country.u8")
        self.projection.astype("<f4").tofile(out / "knn_projection.f32")
        self.mean.astype("<f4").tofile(out / "knn_mean.f32")
        return {"k": K, "k_small": K_SMALL, "softmax_scale": SCALE, "dims": DIMS, "rows": len(self.y), "countries": self.countries, "min_country_rows": MIN_COUNTRY_ROWS}


def frame(values: np.ndarray, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(values, index=index, columns=NAMES)

