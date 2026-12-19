# DetIE: Multilingual Open Information Extraction Inspired by Object Detection

This repository contains the code for the paper 
[DetIE: Multilingual Open Information Extraction Inspired by Object Detection](https://www.aaai.org/AAAI22Papers/AAAI-8073.VasilkovskyM.pdf)
by Michael Vasilkovsky, Anton Alekseev, Valentin Malykh, Ilya Shenbin, Elena Tutubalina, 
Dmitriy Salikhov, Mikhail Stepnov, Andrei Chertok and Sergey Nikolenko.

## Disclaimers

All the results have been obtained using V100 GPU with CUDA 10.1. 

## Preparations

Download the files bundle from 
[here](https://drive.google.com/drive/folders/1SGeQWcFwmL4BaMbCTxVw5-oU69vPW_d-?usp=sharing). Each of them 
should be put into the corresponding directory:
1. folder `version_243` (DetIE_LSOIE) should be copied to: `results/logs/default/version_243`;
2. folder `version_263` (DetIE_IMoJIE) should be copied to: `results/logs/default/version_263`;
3. files `imojie_train_pattern.json`, `lsoie_test10.json` and `lsoie_train10.json` should be copied to `data/wikidata`.

We suggest that you use the provided [Dockerfile](/Dockerfile) to deal with all the dependencies of this project.

E. g. clone this repository, then
```bash
cd DetIE/
docker build -t detie .
nvidia-docker run  -p 8808:8808 -it detie:latest bash
```

Once this docker image starts, we're ready for work.

## Running without Docker (Linux + CUDA, Apple Silicon, CPU)

The code also runs on a current stack: Python 3.10–3.12, torch 2.x, transformers 4.30+/5.x,
pytorch-lightning 2.x, hydra-core 1.3. Nothing in the code depends on CUDA any more: the device is
picked automatically (`cuda` → `mps` → `cpu`, override with `DETIE_DEVICE=cpu`).

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r context/requirements-modern.txt
# weights and data: see "Preparations" above (the Google Drive bundle holds 7z archives)
PYTHONPATH=. pytest -q modules/tests
PYTHONPATH=. python modules/model/test.py model.best_version=243
cd modules/model/evaluation/carb-openie6 && DETIE_VERSION=243 PYTHONPATH=../../../.. python detie_predict.py
```

What is different from the original setup:

* `lapsolver` (C++ extension without Apple Silicon wheels) is optional; `scipy.optimize.linear_sum_assignment`
  is used when it is missing — same assignment, only used for training-time matching.
* The released checkpoints (`version_243`, `version_263`) were saved with pytorch-lightning 1.1.8. They are
  loaded by `modules/model/load.py` (model from `hparams.yaml` + `state_dict`), which also works with
  Lightning 2.x where `load_from_checkpoint` does not. Options missing from an old `hparams.yaml` are filled
  from `config/`, except `join_is`, which is switched off for such checkpoints: with `join_is=False` the
  regenerated CaRB predictions of both released models are identical to the files in
  `modules/model/evaluation/carb-openie6/systems_output/`, with `join_is=True` they are not.
* `train.py` uses Lightning 2 arguments (`accelerator`, `devices`); `+model.limit_train_batches=N`
  / `+model.limit_val_batches=N` are passed through for smoke tests. New runs still land in
  `results/logs/default/version_<N>/`.
* `model.join_tokens` (default `" [is] [of] [from]"`) makes the appended tokens configurable,
  e.g. `" [--] [из]"` for Russian data; `modules/scripts/data/relations_to_indices.py` converts
  `{"texts", "relations"}` JSON with string triplets into the span format expected by `train.py`.
* `pl.metrics` → `torchmetrics`; `collections.Sequence` → `collections.abc.Sequence`;
  the two unit tests that called `find_spans` with a string instead of a list are fixed.

Checked on 2026-12-19 (MacBook Pro M4 Pro, 48 GB, torch 2.16.0, transformers 5.27.1, pytorch-lightning 2.6.6):

| check | result |
|---|---|
| `modules/tests` | 7 passed |
| CaRB predictions of detie243 / detie263 / detie243conj / detie263conj regenerated on MPS | identical tuple sets to the shipped `systems_output` files (603 / 634 / 613 / 634 sentences) |
| same on CPU (detie243) | identical to MPS |
| `carb.py` (s,m) on regenerated outputs | detie243 F1 0.4298, AUC 0.2716; detie263 F1 0.5207, AUC 0.3668 — same as for the shipped files |
| `test.py`, 3200 sentences, batch 32 | MPS 8.3 s (≈385 sent./s), CPU 16.0 s (≈200 sent./s); V100: 708.6 sent./s |
| `train.py` with `+model.limit_train_batches=10 +model.limit_val_batches=3` on MPS | runs end to end, checkpoint written |

The Docker image and `context/requirements.txt` (torch 1.7.1, CUDA 10.1) are unchanged and still work on x86 Linux.

## Taking a minute to read the configs

This project uses [hydra](https://hydra.cc/) library for storing and changing the systems' metadata. The entry point 
to the arguments list that will be used upon running the scripts is the `config/config.yaml` file.

```yaml
defaults:
  - model: detie-cut
  - opt: adam
  - benchmark: carb
```

`model` leads to `config/model/...` subdirectory; please see [detie-cut.yaml](/config/model/detie-cut.yaml) 
for the parameters description.

`opt/adam.yaml` and `benchmark/carb.yaml` are the examples of configurations for the optimizer and the benchmark used.

If you want to change some of the parameters (e.g. `max_epochs`), not modifying the *.yaml files, just run e.g.

```bash
PYTHONPATH=. python some_..._script.py model.max_epochs=2
```

## Training

```
PYTHONPATH=. python3 modules/model/train.py
```

## Inference time

```
PYTHONPATH=. python3 modules/model/test.py model.best_version=243
```

This yields time in seconds when running inference against 
`modules/model/evaluation/oie-benchmark-stanovsky/raw_sentences/all.txt`
using batch size equal to 32.

Should be 708.6 sentences/sec. on NVIDIA Tesla V100 GPU.

## Evaluation

### English sentences

To apply the model to CaRB sentences, run 
```
cd modules/model/evaluation/carb-openie6/
PYTHONPATH=<repo root> python3 detie_predict.py
head -5 systems_output/detie243_output.txt
```

This will save the predictions into the `modules/model/evaluation/carb-openie6/systems_output/` directory. The same
should be done with `modules/model/evaluation/carb-openie6/detie_conj_predictions.py`.

To reproduce the DetIE numbers from the Table 3 in the paper, run

```bash
cd modules/model/evaluation/carb-openie6/
./eval.sh
```

* `detie243` is a codename for DetIE_{LSOIE}
* `detie243conj` is a codename for DetIE_{LSOIE} + IGL-CA
* `detie263` is a codename for DetIE_{IMoJIE}
* `detie263conj` is a codename for DetIE_{IMoJIE} + IGL-CA


## Synthetic data

To generate sentences using Wikidata's triplets, one can run the scripts

```
PYTHONPATH=. python3 modules/scripts/data/generate_sentences_from_triplets.py  wikidata.lang=<lang> 
PYTHONPATH=. python3 modules/scripts/data/download_wikidata_triplets.py  wikidata.lang=<lang>
```
 
 # Cite
 Please cite the original paper if you use this code.
 
 ```bibtex
@inproceedings{Vasilkovsky2022detie,
    author    = {Michael Vasilkovsky, Anton Alekseev, Valentin Malykh, Ilya Shenbin, Elena Tutubalina, 
                Dmitriy Salikhov, Mikhail Stepnov, Andrei Chertok and Sergey Nikolenko},
    title     = {{DetIE: Multilingual Open Information Extraction Inspired by Object Detection}},
    booktitle = {
        {Proceedings of the 36th {AAAI} Conference on Artificial Intelligence}
    },
    year      = {2022}
  }
```
 
 
 # Contact
 
Michael Vasilkovsky  `waytobehigh (at) gmail (dot) com` 
