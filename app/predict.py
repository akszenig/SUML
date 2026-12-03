import joblib
from pathlib import Path
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"

model = joblib.load(MODEL_PATH)

species_names = load_iris().target_names


def predict(features):
    flower = [features]

    prediction = model.predict(flower)[0]

    species = species_names[prediction]

    return species.capitalize()
