
from app.predict import predict


def test_prediction_returns_valid_species():
    # Measurements of a valid Iris flower
    features = [5.1, 3.5, 1.4, 0.2]

    # Call the prediction function
    result = predict(features)

    # Check that the result is a valid Iris species
    assert result in {"Setosa", "Versicolor", "Virginica"}


def test_model_meta_describes_saved_model():
    from app.predict import load_meta

    meta = load_meta()

    # Fields the Streamlit footer relies on
    for key in ("best_model", "metrics", "mlflow_run_id", "version"):
        assert key in meta
    assert {"accuracy", "f1_macro"} <= meta["metrics"].keys()
