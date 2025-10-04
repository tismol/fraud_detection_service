import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from catboost import CatBoostClassifier, Pool
from .preprocessing import preprocess

MODEL_PATH = "/app/models/catboost_fraud.cbm"


def load_model() -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)
    return model


def _predict(df: pd.DataFrame, model: CatBoostClassifier):
    df, features, cat_names = preprocess(df.copy())
    pool = Pool(df[features], cat_features=cat_names)
    proba = model.predict_proba(pool)[:, 1]
    pred = (proba >= 0.4).astype(int)
    return pred, proba, features


def save_submission(pred: np.ndarray, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    submission = pd.DataFrame({
        "index": np.arange(len(pred)),
        "prediction": pred.astype(int)})
    submission.to_csv(os.path.join(out_dir, "sample_submission.csv"), index=False)


def save_feature_importances(model: CatBoostClassifier, feature_names: list[str], out_dir: str):
    importances = model.get_feature_importance()
    pairs = list(zip(feature_names, importances))
    top5 = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:5]
    as_dict = {name: float(val) for name, val in top5}
    with open(os.path.join(out_dir, "top5_feature_importances.json"), 'w') as f:
        json.dump(as_dict, f, indent=4)


def save_plot(proba: np.ndarray, out_dir: str):
    plt.figure(figsize=(6, 4))
    sns.kdeplot(proba, fill=True)
    plt.title("Density")
    plt.xlabel("Probability")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "density_plot.png"))
    plt.close()


def run_scoring(input_csv_path: str, output_dir: str):
    model = load_model()
    df_test = pd.read_csv(input_csv_path)
    pred, proba, features = _predict(df_test, model)
    save_submission(pred, output_dir)
    save_feature_importances(model, features, output_dir)
    save_plot(proba, output_dir)
