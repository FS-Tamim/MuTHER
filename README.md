# MuTHER

Code and dataset for multi-label hostility detection in Bengali text.

## Dataset

`data/HoTexD_split.csv` has 10,535 texts with the labels hostile (H), offensive (O), hate speech (HS), threat (T), defamation (D) and sarcasm (S). The files for the five folds are in the same folder. The texts contain offensive language.

Names of people are replaced by `[NAME]` where they were found, so new training runs can give other scores than the paper.

## Run

```bash
pip install -r requirements.txt
python src/train_transformers.py --cross-validate --seed 42 --models DB MB BBV BB XR
python src/train_transformers.py --cross-validate --seed 42 --models XRL BBL --epochs 8 --search-rates
python src/cross_validate_baselines.py classical
python src/cross_validate_baselines.py neural
python src/select_ensemble.py
python src/cross_validate.py
python src/recompute_results.py
```

Training needs a GPU.

## Licence

The code is under the MIT licence. For the texts see `data/SOURCES.md`.
