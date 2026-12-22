# werkright-model

Training and evaluation code for the models behind [werkright](https://werkright.com): the pay estimate for job ads that state no pay (a yearly salary for employee jobs, a day rate for freelance projects), plus the release's heads that read contract, working time, level, workplace, IT and job field from the ad, and the model that reads pay from the ad text.

This repository holds code only. The exported job ads, the trained weights, the calibration tables and the anchors built from our data are private. Exports live in `data/`, models in `artifacts/`, both are ignored by git. Released models are pushed to a private Hugging Face repository and loaded from there by the API.

## How it works

The design and the reasons behind it are in [docs/design.md](docs/design.md). In short, a pretrained multilingual text encoder is fine-tuned on our ads with stated pay, a model with nested groups (continent, country, region, occupation, company) sits on top of official wage levels, ranges are calibrated per country, and every release has to beat the previous one per country before it ships.

Every experiment is written up in [docs/experiments/](docs/experiments/) with its question, setup, numbers and conclusion.

## Running it

```bash
uv sync    # once, then always --no-sync: a sync replaces the CUDA 12.6 torch build below

# sources, into data/
DATABASE_URL=postgres://... uv run --no-sync python -m werkright_model.sources.export   # every open job with its training fields
uv run --no-sync python -m werkright_model.sources.esco                                 # ESCO occupations in every language
uv run --no-sync python -m werkright_model.sources.anchors                              # official wage levels per country and region
uv run --no-sync python -m werkright_model.sources.asking                               # freelancers' asking day rates

# heads, each evaluated on held out companies, the shipped ones write into artifacts/pay/
uv run --no-sync python -m werkright_model.heads.occupation          # title to ESCO and ISCO for every job
uv run --no-sync python -m werkright_model.heads.paymodel            # the pay model, three evaluations per country
# heads/knn.py (pay of the nearest training titles) and heads/word_net.py (a small net over the ad's words) have no run
# of their own, release.train builds and measures them with the pay model
uv run --no-sync python -m werkright_model.heads.freelance           # the day rate model (release.train ships it)
uv run --no-sync python -m werkright_model.heads.fields --labels <dir>   # contract, working time, level, workplace
uv run --no-sync python -m werkright_model.heads.it --labels <tsv>       # IT or not, from the title vector
uv run --no-sync python -m werkright_model.heads.pay_text --labels <dir> # pay read from the ad text

# release
uv run --no-sync python -m werkright_model.release.export_onnx       # title encoder to ONNX, fp32 and int8, checked
uv run --no-sync python -m werkright_model.release.train             # the release, artifacts/pay/
HF_TOKEN=... uv run --no-sync python -m werkright_model.release.publish      # gate against the live release, then the private repo, tagged by version
DATABASE_URL=... uv run --no-sync python -m werkright_model.release.monitor  # a live release against stated pay, per country
```

The estimate worker (werkright-api's `estimate` command, its own container werkright-estimate, code in `services/estimate`) loads a release by its tag, refuses it unless it reproduces the release's own `vectors.json`, and estimates every open job in the background.

All scripts hold out whole companies for testing and report the median percent error, the share of ads within 15 percent of the stated pay and the mean absolute error, overall and per country.

Older NVIDIA cards (Pascal, for example a GTX 1080) need the PyTorch build for CUDA 12.6, the default wheel no longer ships kernels for them:

```bash
uv pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

## License

AGPL-3.0-only. The code is open, the models trained with it are not part of this repository.
