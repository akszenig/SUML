
from app.predict import predict


def test_prediction_returns_valid_species():
    # Measurements of a valid Iris flower
    features = [5.1, 3.5, 1.4, 0.2]

    # Call the prediction function
    result = predict(features)

    # Check that the result is a valid Iris species
    assert result in {"Setosa", "Versicolor", "Virginica"}
