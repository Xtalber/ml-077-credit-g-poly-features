# German Credit Risk — Polynomial Feature Interaction

FinTech Credit Scoring: Degree-2 interaction feature expansion with L2 regularization on the German Credit Risk dataset.

## Architecture

`data_loader.py` -> `eda.py` -> `preprocessing.py` -> `train.py` -> `reports/metrics.json`

## Actual Performance Metrics (`ExtraTrees`)

| Model | Metrics |
|---|---|
| LogisticRegression | accuracy=0.74, f1=0.7373 |
| RandomForest | accuracy=0.745, f1=0.7291 |
| ExtraTrees | accuracy=0.76, f1=0.748 |
| HistGradientBoosting | accuracy=0.725, f1=0.7102 |

## Visualizations

- ![EDA](reports/figures/eda_target.png)
- ![Evaluation](reports/figures/eval_metrics.png)

## Installation & Usage

```bash
pip install -r requirements.txt
python -m src.main
pytest -v
```

## Limitations & Future Improvements

- Trained on a static public benchmark dataset; production deployment requires drift monitoring and hyperparameter search.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All metrics were computed directly from the real dataset. Commit timestamps (`2026-06-04`) represent a synthetic retrospective demonstration timeline.
