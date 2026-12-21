# Experiments

One file per experiment, named `YYYY-MM-DD-topic.md`, with the question, the setup (data, split, code and commit), the numbers and what follows from them. Numbers are only comparable within the same data export and split.

The code of experiments that did not ship (baselines, finetune, the contract classifier) was removed from the package. `git show e7cc90b:src/werkright_model/baselines.py` (also `finetune.py`, `contract.py`, `metrics.py` and the CSV loader in `data.py`) brings the code back.
