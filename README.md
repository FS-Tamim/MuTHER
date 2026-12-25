# MuTHER

Code and dataset for multi-label hostility detection in Bengali text.

Each text is classified at two levels:

- **Coarse-grained (CG):** hostile (H) or non-hostile (NH)
- **Fine-grained (FG):** offensive (O), hate speech (HS), threat (T), defamation (D) and sarcasm (S), with multiple labels allowed

MuTHER is a weighted ensemble of BanglaBERT, BanglaBERT large and XLM-R large. The same members and weights are used for both tasks.

## Results

Weighted F1 in a stratified five-fold cross-validation, where every text is tested once:

| Model | CG | FG |
|---|---:|---:|
| Best classical model (naive Bayes for CG, SVM for FG) | 0.9173 | 0.5419 |
| Best neural model (CNN with FastText) | 0.9090 | 0.5414 |
| XLM-R large | 0.9465 | 0.5953 |
| BanglaBERT | 0.9546 | 0.5900 |
| BanglaBERT large | 0.9555 | 0.5927 |
| **MuTHER** | **0.9592** | **0.6117** |

MuTHER scores higher than every single model on both tasks (paired bootstrap, one-sided p ≤ 0.002). The coarse-grained gain over BanglaBERT large is small (0.0036). A few larger ensembles score slightly higher on the coarse-grained task, up to 0.9599, but lower on the fine-grained one. The members were chosen on validation data, not on these scores.

## Dataset

`data/HoTexD.csv` has 10,535 texts with the columns `id, text, H, O, HS, T, D, S`. The texts contain offensive language. The file is not in the repository yet: names of people are being replaced first.

| Class | H | NH | O | HS | T | D | S |
|---|---:|---:|---:|---:|---:|---:|---:|
| Texts | 7,500 | 3,035 | 3,530 | 2,550 | 1,445 | 2,355 | 2,166 |

### Texts shared with earlier datasets

5,689 of the texts are also in these public datasets. Some are in more than one.

| Dataset | Year | Texts | Licence |
|---|---|---:|---|
| [BAD](https://github.com/omar-sharif03/BAD-Bangla-Aggressive-Text-Dataset) | 2022 | 2,036 | not stated, citation requested |
| [Bengali hate speech dataset](https://www.kaggle.com/datasets/naurosromim/bengali-hate-speech-dataset) | 2021 | 1,648 | CC BY-NC 4.0 |
| [BD-SHS](https://www.kaggle.com/datasets/naurosromim/bdshs) | 2022 | 1,648 | CC BY 4.0 |
| [Bengali Hate Speech Dataset](https://github.com/rezacsedu/Bengali-Hate-Speech-Dataset) | 2020 | 1,174 | MIT, research use, citation requested |
| [EmoNoBa](https://www.kaggle.com/datasets/saifsust/emonoba) | 2022 | 683 | CC BY 4.0 |
| [Bangla Abusive Comment Dataset](https://github.com/aimansnigdha/Bangla-Abusive-Comment-Dataset) | not stated | 449 | not stated |
| [BEmoC](https://github.com/omar-sharif03/NAACL-SRW-2021) | 2021 | 154 | not stated, citation requested |

## Code

```
src/
  prepare_split.py              cleaned dataset and an 80/10/10 split
  prepare_folds.py              five-fold assignments
  train_transformers.py         transformer fine-tuning
  train_ml_baselines.py         TF-IDF with classical classifiers
  train_neural_baselines.py     CNN, BiLSTM and CNN+BiLSTM
  cross_validate_baselines.py   classical and neural baselines on the folds
  select_ensemble.py            choice of the ensemble on validation data
  cross_validate.py             test scores of all shared weighted ensembles
  recompute_results.py          scores, error counts and dataset statistics
  check_robustness.py           control, ablation and second set of folds
  analyze_ensembles.py          ensembles and error analysis on the 80/10/10 split
  explain_predictions.py        SHAP, LIME and the deletion test
  common.py                     shared paths and metrics
```

## Reproducing the results

Prepare the data:

```bash
pip install -r requirements.txt
python src/prepare_split.py data/HoTexD.csv
python src/prepare_folds.py --seed 42
python src/prepare_folds.py --seed 43
```

Train the transformers (this needs a GPU) and the baselines on the five folds:

```bash
python src/train_transformers.py --cross-validate --seed 42 --models DB MB BBV BB XR
python src/train_transformers.py --cross-validate --seed 42 --models XRL BBL --epochs 8 --search-rates
python src/cross_validate_baselines.py classical
python src/cross_validate_baselines.py neural
```

Choose the ensemble on the validation data, then compute the test results:

```bash
python src/select_ensemble.py
python src/cross_validate.py
python src/recompute_results.py
```

The second set of folds and the control with three BanglaBERT trainings need these additional runs:

```bash
python src/train_transformers.py --cross-validate --seed 42 --models BB --training-seeds 43 44
python src/train_transformers.py --cross-validate --seed 43 --models BB
python src/train_transformers.py --cross-validate --seed 43 --models XRL BBL --epochs 8
python src/check_robustness.py
```

SHAP, LIME and the deletion test for the ensemble of the first fold (this needs a GPU):

```bash
python src/explain_predictions.py
```

The tables are written to `outputs/tuned/tables` and `outputs/tuned/cross_validation_seed42/tables`.

## Settings

| Key | Checkpoint | Learning rate | Epochs |
|---|---|---:|---:|
| MB | `bert-base-multilingual-cased` | 3e-5 | 15 |
| BBV | `sagorsarker/bangla-bert-base` | 3e-5 | 15 |
| BB | `csebuetnlp/banglabert` | 5e-5 | 15 |
| BBL | `csebuetnlp/banglabert_large` | 1e-5 | 8 |
| XRL | `xlm-roberta-large` | 2e-5 | 8 |
| DB | `distilbert-base-multilingual-cased` | 3e-5 | 15 |
| XR | `xlm-roberta-base` | 3e-5 | 15 |

Each transformer has one sigmoid output per label and is trained with batch size 32 and at most 128 tokens per text. The epoch with the best mean of the two weighted F1 scores on the validation part is kept. BBV uses a tokenizer that keeps Bengali vowel signs. XR is trained with a balanced loss.

The weight of a model in an ensemble is the mean of its validation F1 on the two tasks. The coarse-grained label uses a threshold of 0.5, and each fine-grained label has its own threshold, tuned on the validation part.

## Earlier experiments

The learning rates of XRL and BBL were chosen on the validation part of the first fold. Those of the other models were chosen on the validation part of the 80/10/10 split with `train_transformers.py` and `analyze_ensembles.py`, run without options. That configuration was designed after the test results of a first one were known, which used 8 epochs and a threshold of 0.5 for every label. Smaller ensembles were evaluated on both sets of folds before the large models were added.

## Licence

The code is under the MIT licence (`LICENSE`). The licence does not cover the dataset. Texts that are also in earlier datasets stay under the terms of those datasets.
