"""The pay model, a small neural net over the words of an ad's title and description, for employees and freelance
projects alike. The API runs it in Rust. It learns log yearly pay, a project's day rate counts for FREELANCE_DAYS days.

It does not predict one number but a probability for each of BUCKETS pay buckets, STEP apart in log pay. That beat one
number by a full point of median error (docs/experiments/2026-12-22-pay-buckets.md) and gives every ad its own range.
Half of the nets place their buckets around the median pay of the ad's country, so a country with few ads does not have
to teach a shifted distribution, the other half use the same buckets everywhere. All of them are added up on one grid.
The estimate is the mean of the WINDOW_BUCKETS neighbouring buckets that hold the most probability, the range goes from the 10 to
the 90 percent quantile, stretched per country until it holds 80 percent of held out ads (`Ranges`).

Inputs are the title's words, word pairs and character 3 to 5 grams and the description's words and word pairs, plus one
row per value of the pay model's categories. An n-gram has a row when at least MIN_ADS training ads hold it, the
release ships its FNV hash as the key. Hashing every n-gram into a fixed number of rows instead cost 0.4 points, the
rare ones drown the others. Each of the three n-gram groups counts as (1 + ln count) * idf at unit length. Next to
them go the wage levels, the asked years of experience and the title vector. The rows sum to HIDDEN numbers, then a
layer of LAYER and the output. SEEDS nets are trained for each of the two placements.

Pay must not be read from the text, so `cut` takes out WINDOW characters around every digit and currency sign and the
title loses its digits. The API does the same before it reads the words.

Files are net.json (sizes, scaling, category values, buckets, ranges), net_keys.u64 (the n-grams' hashes in row order),
net_rows.i8 (the rows of all nets, one byte a weight) and net.f32 (idf, the byte weights' scales, the layers).
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from werkright_model.heads.fields import WORD, fnv
from werkright_model.heads.paymodel import ANY, CATEGORIES, PROJECT, market, per_market

HIDDEN, LAYER, SEEDS = 128, 128, 3
TEXT_CHARS, WINDOW = 3000, 80
MIN_ADS, MIN_CODE_ADS = 30, 5
EPOCHS = 4
# The grid covers 3,000 to 1.2 million euros a year, a net's buckets a factor of 6.8 to both sides of its middle.
STEP, START, GRID, BUCKETS = 0.015, 8.0, 400, 256
SPREAD, WINDOW_BUCKETS = 2, 13
# A country's median pay counts with its ads, the median of all ads with this many.
COUNTRY_PRIOR = 20
LOW, HIGH = 0.1, 0.9
WORKERS = 8
GROUPS = 3
DENSE = ["wage_region", "wage_country", "wage_occupation"]
TRIGGER = re.compile(r"\d|[€£$]|\b(?:EUR|GBP|CHF)\b")
DIGIT = re.compile(r"\d")

hashed = lru_cache(maxsize=1 << 20)(fnv)


def cut(text: str) -> str:
    """The text without WINDOW characters on both sides of every digit, currency sign and currency code."""
    out, at = [], 0
    for m in TRIGGER.finditer(text):
        start = m.start() - WINDOW
        if start > at:
            out.append(text[at:start])
        out.append(" ")
        at = m.end() + WINDOW
    out.append(text[at:])
    return "".join(out)


def words(text: str, part: str) -> list[str]:
    found = WORD.findall(text.lower())
    return [f"{part}w:{w}" for w in found] + [f"{part}w:{a} {b}" for a, b in zip(found, found[1:])]


def chars(text: str) -> list[str]:
    padded = [f" {w} " for w in WORD.findall(text.lower())]
    return [f"tc:{p[i : i + n]}" for p in padded for n in range(3, 6) for i in range(len(p) - n + 1)]


def keys(ad: tuple[str, str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per n-gram group the hashes an ad holds and how often."""
    title, text = DIGIT.sub(" ", ad[0]), cut(ad[1][:TEXT_CHARS])
    groups = [words(title, "t"), chars(title), words(text, "d")]
    return [np.unique(np.array([hashed(g) for g in group], dtype=np.uint64), return_counts=True) for group in groups]


@dataclass
class Grams:
    """One n-gram group, the hashes found in at least MIN_ADS ads and how often each ad (a row) holds them."""

    keys: np.ndarray
    counts: csr_matrix


def grams(titles: pd.Series, texts: pd.Series) -> list[Grams]:
    ads = list(zip(titles, texts.fillna("")))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(keys, ads, chunksize=500))
    out = []
    for g in range(GROUPS):
        ad = np.repeat(np.arange(len(ads)), [len(r[g][0]) for r in rows])
        found, n = np.concatenate([r[g][0] for r in rows]), np.concatenate([r[g][1] for r in rows])
        kept, held = np.unique(found, return_counts=True)
        kept = kept[held >= MIN_ADS]
        at = np.minimum(np.searchsorted(kept, found), len(kept) - 1)
        has = kept[at] == found
        out.append(Grams(kept, csr_matrix((n[has].astype(np.float32), (ad[has], at[has])), shape=(len(ads), len(kept)))))
    return out


def quantize(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(np.abs(rows).max(axis=-1), 1e-12) / 127
    return np.rint(rows / scale[..., None]).astype(np.int8), scale.astype(np.float32)


class Layers(torch.nn.Module):
    def __init__(self, rows: int, dense: int):
        super().__init__()
        self.rows = torch.nn.EmbeddingBag(rows, HIDDEN, mode="sum")
        torch.nn.init.normal_(self.rows.weight, 0, 0.05)
        self.dense = torch.nn.Linear(dense, HIDDEN)
        self.layer = torch.nn.Linear(HIDDEN, LAYER)
        self.out = torch.nn.Linear(LAYER, BUCKETS)

    def forward(self, bag: tuple[torch.Tensor, torch.Tensor, torch.Tensor], dense: torch.Tensor) -> torch.Tensor:
        drop = torch.nn.functional.dropout
        x = self.rows(bag[0], bag[1], per_sample_weights=bag[2]) + self.dense(dense)
        x = self.layer(drop(torch.relu(x), 0.3, self.training))
        return self.out(drop(torch.relu(x), 0.2, self.training))


def middle(p: np.ndarray) -> np.ndarray:
    """Log pay in the middle of the densest WINDOW_BUCKETS neighbouring buckets, weighted by their probability."""
    total = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    first = (total[:, WINDOW_BUCKETS:] - total[:, :-WINDOW_BUCKETS]).argmax(axis=1)
    at = first[:, None] + np.arange(WINDOW_BUCKETS)
    held = np.take_along_axis(p, at, axis=1)
    return (held * (START + (at + 0.5) * STEP)).sum(axis=1) / held.sum(axis=1)


def quantile(p: np.ndarray, q: float) -> np.ndarray:
    """Log pay below which the share q of the probability lies."""
    total = np.cumsum(p, axis=1)
    at = np.minimum((total < q).sum(axis=1), GRID - 1)
    row = np.arange(len(p))
    return START + (at + np.clip((q - (total[row, at] - p[row, at])) / np.maximum(p[row, at], 1e-12), 0, 1)) * STEP


class Ranges:
    """How far the distance from the median to the LOW and HIGH quantile is stretched per market, a country for
    employees and `<country>/freelance` for projects."""

    def __init__(self, cal: pd.DataFrame, p: np.ndarray):
        low, half, high = (quantile(p, q) for q in (LOW, 0.5, HIGH))
        y = cal.y.to_numpy()
        self.stretch = per_market(cal, np.where(y < half, (half - y) / (half - low), (y - half) / (high - half)))

    def of(self, p: np.ndarray, ads: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        low, half, high = (quantile(p, q) for q in (LOW, 0.5, HIGH))
        by, mid = market(ads).map(lambda m: self.stretch.get(m, self.stretch[ANY[m.endswith(PROJECT)]])).to_numpy(), middle(p)
        return np.minimum(half - by * (half - low), mid), np.maximum(half + by * (high - half), mid)


@dataclass
class Inputs:
    """What the net reads, for every ad of the data frame it was made from."""

    groups: list[Grams]
    codes: np.ndarray
    wages: np.ndarray
    experience: np.ndarray
    titles: np.ndarray

    def __getitem__(self, ix: np.ndarray) -> "Inputs":
        return Inputs([Grams(g.keys, g.counts[ix]) for g in self.groups], self.codes[ix], self.wages[ix], self.experience[ix], self.titles[ix])


def inputs(df: pd.DataFrame, emb: np.ndarray, levels: dict[str, list[str]], wages: pd.DataFrame, groups: list[Grams]) -> Inputs:
    codes = np.column_stack([pd.Categorical(df[c], categories=v).codes for c, v in levels.items()]).astype(np.int64)
    return Inputs(groups, codes, wages[DENSE].to_numpy(dtype=np.float32), df.experience_years.to_numpy(dtype=np.float32, na_value=np.nan), emb.astype(np.float32))


class Net:
    """The nets trained on `x` and `y` (log pay) of ads in `country`, SEEDS around the country's pay, then SEEDS without."""

    def __init__(self, x: Inputs, y: np.ndarray, country: pd.Series, levels: dict[str, list[str]]):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.levels = levels
        sizes = [len(v) for v in levels.values()]
        ads = [np.bincount(g.counts.indices, minlength=len(g.keys)) for g in x.groups]
        self.keys = np.concatenate([g.keys[a >= MIN_ADS] for g, a in zip(x.groups, ads)])
        # Row of every column of a group, -1 for an n-gram too few training ads hold.
        starts = np.cumsum([0] + [np.sum(a >= MIN_ADS) for a in ads])
        self.columns = [np.where(a >= MIN_ADS, start + np.cumsum(a >= MIN_ADS) - 1, -1) for a, start in zip(ads, starts)]
        self.offsets = [len(self.keys) + int(o) for o in np.cumsum([0] + sizes[:-1])]
        width = len(self.keys) + sum(sizes)
        self.idf = np.zeros(width, dtype=np.float32)
        kept = np.concatenate([a[a >= MIN_ADS] for a in ads])
        self.idf[: len(kept)] = np.log((1 + len(y)) / (1 + kept)) + 1
        for offset, size, codes in zip(self.offsets, sizes, x.codes.T):
            self.idf[offset : offset + size] = np.bincount(codes[codes >= 0], minlength=size) >= MIN_CODE_ADS
        self.wage_mean, self.wage_std = np.nanmean(x.wages, axis=0), np.nanstd(x.wages, axis=0)
        pay = pd.Series(y, index=country.index).groupby(country).agg(["median", "size"])
        level = (pay["median"] * pay["size"] + np.median(y) * COUNTRY_PRIOR) / (pay["size"] + COUNTRY_PRIOR)
        self.first = {"*": first_bucket(np.median(y))} | {c: first_bucket(v) for c, v in level.items()}
        rows, dense = self.rows(x), self.dense(x)
        self.nets = []
        for relative in (True, False):
            at = torch.tensor((y - START) / STEP - 0.5 - self.starts(country, relative), dtype=torch.float32, device=self.device)
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                order = np.random.RandomState(seed)
                net = Layers(width, dense.shape[1]).to(self.device)
                step = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
                buckets = torch.arange(BUCKETS, device=self.device)
                for epoch in range(EPOCHS):
                    size, ix = 256 * 2**epoch, order.permutation(len(y))
                    for i in range(0, len(ix), size):
                        k = np.sort(ix[i : i + size])
                        target = (-(((at[k][:, None] - buckets) / SPREAD) ** 2) / 2).softmax(1)
                        loss = torch.nn.functional.cross_entropy(net(self.bag(rows, k), dense[k]), target)
                        step.zero_grad()
                        loss.backward()
                        step.step()
                self.nets.append(self.pack(net))
                del net, step
                torch.cuda.empty_cache()

    def starts(self, country: pd.Series, relative: bool) -> np.ndarray:
        """The grid bucket each ad's buckets start at."""
        return country.map(lambda c: self.first.get(c, self.first["*"]) if relative else self.first["*"]).to_numpy(dtype=np.int64)

    def rows(self, x: Inputs) -> csr_matrix:
        """The filled rows of every ad and their values."""
        cols, vals, ads = [], [], []
        for g, columns in zip(x.groups, self.columns):
            at = columns[g.counts.indices]
            has = at >= 0
            ad = np.repeat(np.arange(g.counts.shape[0]), np.diff(g.counts.indptr))[has]
            v = (1 + np.log(g.counts.data[has])) * self.idf[at[has]]
            norm = np.sqrt(np.bincount(ad, v * v, minlength=g.counts.shape[0]))
            cols.append(at[has])
            vals.append(v / norm[ad])
            ads.append(ad)
        for offset, codes in zip(self.offsets, x.codes.T):
            has = np.flatnonzero(codes >= 0)
            has = has[self.idf[offset + codes[has]] > 0]
            cols.append(offset + codes[has])
            vals.append(np.ones(len(has)))
            ads.append(has)
        where = (np.concatenate(ads), np.concatenate(cols))
        return csr_matrix((np.concatenate(vals).astype(np.float32), where), shape=(len(x.codes), len(self.idf)))

    def dense(self, x: Inputs) -> torch.Tensor:
        wages = np.nan_to_num((x.wages - self.wage_mean) / self.wage_std)
        years = np.column_stack([np.nan_to_num(x.experience) / 10, np.isnan(x.experience)])
        return torch.from_numpy(np.column_stack([wages, years, x.titles]).astype(np.float32)).to(self.device)

    def bag(self, rows: csr_matrix, ix: np.ndarray | slice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = rows[ix]
        return tuple(torch.from_numpy(a).to(self.device) for a in (m.indices.astype(np.int64), m.indptr[:-1].astype(np.int64), m.data))

    def pack(self, net: Layers) -> Layers:
        """The net with its rows rounded to the bytes the release ships, so every number measured is the shipped one."""
        weight = net.rows.weight.detach().cpu().numpy() * (self.idf > 0)[:, None]
        small, scale = quantize(weight)
        net.small, net.scale = small, scale
        net.rows.weight.data = torch.from_numpy(small * scale[:, None])
        return net.cpu()

    def predict(self, x: Inputs, country: pd.Series) -> np.ndarray:
        """The probability of every grid bucket, the mean of all nets."""
        rows, dense = self.rows(x), self.dense(x)
        out = np.zeros((len(country), GRID), dtype=np.float32)
        for n, net in enumerate(self.nets):
            net.to(self.device).eval()
            with torch.no_grad():
                parts = [net(self.bag(rows, slice(i, i + 2048)), dense[i : i + 2048]).softmax(1).cpu().numpy() for i in range(0, len(out), 2048)]
            net.cpu()
            at = self.starts(country, n < SEEDS)[:, None] + np.arange(BUCKETS)
            np.put_along_axis(out, at, np.take_along_axis(out, at, axis=1) + np.concatenate(parts) / len(self.nets), axis=1)
        return out

    def write(self, out: Path, ranges: Ranges) -> dict:
        self.keys.astype("<u8").tofile(out / "net_keys.u64")
        np.stack([n.small for n in self.nets], axis=1).tofile(out / "net_rows.i8")
        flat = lambda t: t.detach().numpy().ravel()
        parts = [self.idf, np.stack([n.scale for n in self.nets], axis=1).ravel()]
        for n in self.nets:
            # Weights go input by input, so the API adds one row per input number.
            parts += [flat(n.dense.weight.T), flat(n.dense.bias), flat(n.layer.weight.T), flat(n.layer.bias), flat(n.out.weight.T), flat(n.out.bias)]
        np.concatenate(parts).astype("<f4").tofile(out / "net.f32")
        spec = {
            "ngrams": len(self.keys), "rows": len(self.idf), "nets": len(self.nets), "relative": SEEDS, "hidden": HIDDEN, "layer": LAYER,
            "text_chars": TEXT_CHARS, "window": WINDOW, "levels": list(self.levels.items()), "offsets": self.offsets,
            "wage_mean": self.wage_mean.tolist(), "wage_std": self.wage_std.tolist(),
            "step": STEP, "start": START, "grid": GRID, "buckets": BUCKETS, "window_buckets": WINDOW_BUCKETS, "first": self.first,
            "low": LOW, "high": HIGH, "stretch": ranges.stretch,
        }
        (out / "net.json").write_text(json.dumps(spec))
        return {k: spec[k] for k in ("ngrams", "nets")}


def first_bucket(middle: float) -> int:
    """Where BUCKETS buckets around this log pay start on the grid."""
    return int(np.clip(round((middle - START) / STEP - BUCKETS / 2), 0, GRID - BUCKETS))
