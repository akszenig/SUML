"""Train four Iris classifiers, track them with MLflow, keep the best one.

Start the tracking server first (from the project root):
    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

Then run:
    python train_model.py

Data split (stratified, random_state=42):
    train      60%  -> fit()
    validation 20%  -> metrics logged for every run, used to pick the winner
    test       20%  -> evaluated once, on the winner only, after the choice
"""

import json
import os
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no GUI needed to save images
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"


def build_models():
    """The four candidates. Scale-sensitive models get a StandardScaler in a Pipeline."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            # SVC has no predict_proba by default; calibration adds it so
            # ROC-AUC can be computed (sklearn 1.9 replacement for probability=True)
            ("clf", CalibratedClassifierCV(
                SVC(C=1.0, kernel="rbf", gamma="scale", random_state=RANDOM_STATE),
                method="sigmoid", ensemble=False,
            )),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="uniform")),
        ]),
    }


# Internal sklearn types that MLflow's skops serializer won't save unless trusted.
# Safe here: we trained these models ourselves in this script.
SKOPS_TRUSTED_TYPES = {
    "Random Forest": ["sklearn.tree._tree.Tree"],
    "SVM": ["sklearn.calibration._CalibratedClassifier",
            "sklearn.calibration._SigmoidCalibration"],
    "KNN": ["sklearn.metrics._dist_metrics.EuclideanDistance64",
            "sklearn.neighbors._kd_tree.KDTree"],
}

# Only the parameters that matter for each algorithm, not the full get_params() dump.
RELEVANT_PARAMS = {
    "Random Forest": ["n_estimators", "max_depth", "random_state"],
    "Logistic Regression": ["C", "max_iter", "random_state"],
    "SVM": ["C", "kernel", "gamma", "random_state"],
    "KNN": ["n_neighbors", "weights"],
}


def relevant_params(name, model):
    estimator = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    params = {}
    if isinstance(estimator, CalibratedClassifierCV):
        params["calibration"] = estimator.method
        estimator = estimator.estimator
    params.update({k: estimator.get_params()[k] for k in RELEVANT_PARAMS[name]})
    params["scaling"] = "StandardScaler" if isinstance(model, Pipeline) else "none"
    return params


def compute_metrics(model, X, y):
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "precision_macro": precision_score(y, y_pred, average="macro"),
        "recall_macro": recall_score(y, y_pred, average="macro"),
    }
    # ROC-AUC needs class probabilities; skip it (don't fake a 0) if unavailable.
    if hasattr(model, "predict_proba"):
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            y, model.predict_proba(X), multi_class="ovr", average="macro"
        )
    return metrics, y_pred


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = list(iris.target_names)

    # One reproducible split shared by all four models.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"Split: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"Tracking URI: {TRACKING_URI} | experiment: {EXPERIMENT_NAME}\n")

    results = []
    for name, model in build_models().items():
        with mlflow.start_run(run_name=name) as run, \
                tempfile.TemporaryDirectory() as tmp:  # own dir per run: no overwrites
            tmp = Path(tmp)

            model.fit(X_train, y_train)  # validation/test data never reach fit()
            metrics, y_pred = compute_metrics(model, X_val, y_val)

            mlflow.log_params(relevant_params(name, model))
            mlflow.log_metrics(metrics)
            mlflow.set_tags({
                "version": PROJECT_VERSION,
                "model_name": name,
                "metrics_split": "validation",
                "selection_metric": "f1_macro (tie-break: roc_auc_ovr_macro, accuracy)",
                "roc_auc": "calculated" if "roc_auc_ovr_macro" in metrics else "not_calculated",
            })

            # Artifact 1: confusion matrix image
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                y_val, y_pred, display_labels=class_names, cmap="Blues", ax=ax
            )
            ax.set_title(f"{name} - validation confusion matrix")
            fig.tight_layout()
            fig.savefig(tmp / "confusion_matrix.png")
            plt.close(fig)
            mlflow.log_artifact(str(tmp / "confusion_matrix.png"))

            # Artifact 2: classification report
            report = classification_report(y_val, y_pred, target_names=class_names, digits=4)
            (tmp / "classification_report.txt").write_text(
                f"{name} - validation split\n\n{report}"
            )
            mlflow.log_artifact(str(tmp / "classification_report.txt"))

            # Artifact 3: serialized .joblib model
            joblib.dump(model, tmp / "model.joblib")
            mlflow.log_artifact(str(tmp / "model.joblib"))

            # Artifact 4: MLflow model (what gets registered later, if it wins)
            model_info = mlflow.sklearn.log_model(
                model, name="model", input_example=X_train[:3],
                skops_trusted_types=SKOPS_TRUSTED_TYPES.get(name),
            )

            results.append({
                "name": name,
                "model": model,
                "metrics": metrics,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
            })
            print(f"{name:20s} f1_macro={metrics['f1_macro']:.4f} "
                  f"accuracy={metrics['accuracy']:.4f}  run_id={run.info.run_id}")

    # Pick the winner only after all four runs are finished.
    # F1-macro decides; on a tie (common with only 30 validation flowers)
    # fall back to ROC-AUC, then accuracy, then list order.
    def ranking_key(r):
        m = r["metrics"]
        return (m["f1_macro"], m.get("roc_auc_ovr_macro", -1.0), m["accuracy"])

    ranked = sorted(results, key=ranking_key, reverse=True)  # stable sort
    best = ranked[0]
    print("\nRanking (f1_macro, then roc_auc_ovr_macro, then accuracy):")
    for i, r in enumerate(ranked, 1):
        m = r["metrics"]
        roc = m.get("roc_auc_ovr_macro")
        print(f"  {i}. {r['name']:20s} f1_macro={m['f1_macro']:.4f} "
              f"roc_auc={'n/a' if roc is None else f'{roc:.4f}'} accuracy={m['accuracy']:.4f}")

    # Final check on the held-out test set, for the winner only.
    test_metrics, _ = compute_metrics(best["model"], X_test, y_test)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("selected_as_best", "true")

    # Register only the winner. Re-running creates a new version of IrisModel.
    registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)

    # Save the same fitted object that produced the winning run, plus its metadata.
    APP_DIR.mkdir(exist_ok=True)
    joblib.dump(best["model"], MODEL_PATH)
    meta = {
        "best_model": best["name"],
        "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
        "metrics_split": "validation",
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "mlflow_run_id": best["run_id"],
        "mlflow_experiment": EXPERIMENT_NAME,
        "mlflow_experiment_id": experiment.experiment_id,
        "registered_model": REGISTERED_MODEL_NAME,
        "registry_version": int(registered.version),
        "version": PROJECT_VERSION,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")

    # Sanity check: the saved file loads and predicts.
    loaded = joblib.load(MODEL_PATH)
    sample = [[5.1, 3.5, 1.4, 0.2]]
    print(f"\nReloaded {MODEL_PATH.name} predicts {sample[0]} -> "
          f"{class_names[loaded.predict(sample)[0]]}")

    print(f"\nBest model: {best['name']} "
          f"(validation f1_macro={best['metrics']['f1_macro']:.4f}, "
          f"test f1_macro={test_metrics['f1_macro']:.4f})")
    print(f"Run ID: {best['run_id']}")
    print(f"Registered: {REGISTERED_MODEL_NAME} version {registered.version}")
    print(f"Saved: {MODEL_PATH.relative_to(APP_DIR.parent)}, "
          f"{META_PATH.relative_to(APP_DIR.parent)}")


if __name__ == "__main__":
    main()
