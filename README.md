---
title: Wheat Seed Classifier
sdk: gradio
app_file: app.py
---

# Wheat Seed Classifier – End-to-End MLOps Project

A deep-learning model (TensorFlow/Keras) that predicts the variety of a wheat kernel
(**Kama, Rosa or Canadian**) from 7 measurements. The project covers the full pipeline:
data → exploration → training → evaluation → experiment tracking (MLflow) → cloud deployment.

- **Live app:** <PUT YOUR HUGGING FACE SPACE URL HERE>
- **Dataset:** [Wheat Seeds (Kaggle)](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci), originally from the UCI repository
- **Team:** <Name 1>, <Name 2>

## Pipeline

| Stage | What we do | Where |
|---|---|---|
| Data loading | Load 210 seeds, 7 numeric features, 3 classes | `train.py` step 1 |
| Exploration | Class counts, histograms, correlation heatmap | `train.py` step 2, `plots/` |
| Preparation | 80/20 stratified train/test split, normalization layer | `train.py` step 3–4 |
| Modeling | Dense neural network: 7 → N → N/2 → 3 (softmax) | `train.py` step 4 |
| Tuning | 3 settings of layer size / learning rate / epochs | `train.py` step 5 |
| Evaluation | Test accuracy, training curve, confusion matrix | `plots/` |
| Tracking | Params, metrics and charts logged for every run | MLflow (`mlruns/`) |
| Deployment | Gradio web app on Hugging Face Spaces | `app.py` |

## How to run it

```bash
pip install -r requirements.txt
python train.py      # trains, logs to MLflow, saves model/seeds_model.keras
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://localhost:5000 to compare runs
python app.py        # open http://127.0.0.1:7860 to try the app locally
```

## Results

Best test accuracy: **<fill in from train.py output>**

![Confusion matrix](plots/confusion_matrix.png)
![Training curve](plots/training_curve.png)

## Files

```
train.py            data, charts, training, MLflow tracking
app.py              web app for predictions
model/              saved Keras model (created by train.py)
plots/              charts (created by train.py)
requirements.txt    Python packages
```
