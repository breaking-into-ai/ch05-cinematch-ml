# Chapter 5 — CineMatch Rating Predictor (End-to-End ML)

Companion code for **Breaking Into AI**, Chapter 5: *Machine Learning Fundamentals — From Theory to Code*.

A complete ML pipeline that follows the "baseline first" philosophy: split, baseline, feature engineering, model comparison with cross-validation, final test evaluation, and feature importance.

## Setup
```bash
pip install -r requirements.txt
python cinematch_ml.py            # uses synthetic data by default
python cinematch_ml.py --movielens  # downloads MovieLens 100K (~5 MB)
```
