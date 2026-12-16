import json
import joblib
from pathlib import Path
from sklearn.datasets import load_iris

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"      # written by train_model.py
META_PATH = APP_DIR / "model_meta.json"    # describes which run produced it

model = joblib.load(MODEL_PATH)

species_names = load_iris().target_names


def predict(features):
    flower = [features]

    prediction = model.predict(flower)[0]

    species = species_names[prediction]

    return species.capitalize()


def load_meta():
    """Metadata of the model in MODEL_PATH (best model, metrics, MLflow run ID)."""
    return json.loads(META_PATH.read_text())
