# Wheat Seed Classifier – End-to-End MLOps Project

A deep-learning model (TensorFlow/Keras) that predicts the variety of a wheat kernel
(**Kama, Rosa or Canadian**) from 7 measurements. The project covers the full pipeline:
data → exploration → training → evaluation → experiment tracking (MLflow) → cloud deployment.

- **Live app:** [<PUT YOUR STREAMLIT APP URL HERE>](https://wheat-seed-classifier.streamlit.app)
- **Dataset:** [Wheat Seeds (Kaggle)](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci), originally from the UCI repository
- **Team:** Giulio Marotti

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
| Deployment | Streamlit web app on Streamlit Community Cloud (local Gradio version also included) | `streamlit_app.py`, `app.py` |

## How to run it

```bash
pip install -r requirements.txt
python train.py      # trains, logs to MLflow, saves model/seeds_model.keras
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://localhost:5000 to compare runs
streamlit run streamlit_app.py   # the deployed app, at http://localhost:8501
python app.py                    # Gradio version, at http://127.0.0.1:7860
```

## Results

Best test accuracy: **83.3%** (all 3 settings reached the same accuracy)

![Confusion matrix](plots/confusion_matrix.png)
![Training curve](plots/training_curve.png)

## Files

```
train.py            data, charts, training, MLflow tracking
streamlit_app.py    web app deployed to the cloud
app.py              same app built with Gradio (local)
model/              saved Keras model (created by train.py)
plots/              charts (created by train.py)
requirements.txt    Python packages
```
