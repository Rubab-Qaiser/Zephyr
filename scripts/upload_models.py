"""Upload locally generated model artifacts to Hopsworks."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage import save_model


MODEL_FILES = {
    "ridge_multioutput": "models/ridge_multioutput.joblib",
    "rf_multioutput": "models/rf_multioutput.joblib",
    "lstm_multioutput": "models/lstm_multioutput.joblib",
    "logistic_classifier": "models/logistic_classifier.joblib",
}


def main():
    results = json.loads(Path("training_results.json").read_text())
    uploaded = {}

    for name, path in MODEL_FILES.items():
        model_path = Path(path)
        if not model_path.exists():
            uploaded[name] = {"status": "missing", "path": path}
            continue

        result_key = {
            "ridge_multioutput": "ridge",
            "rf_multioutput": "rf",
            "lstm_multioutput": "lstm",
            "logistic_classifier": "logistic_classifier",
        }[name]
        model_results = results[result_key]
        if name == "logistic_classifier":
            metrics = {
                "accuracy": model_results["accuracy"],
                "f1": model_results["f1"],
                "auc": model_results["auc"],
            }
        else:
            rmse_values = [
                metrics["rmse"]
                for metrics in model_results.values()
                if metrics.get("rmse") is not None
            ]
            metrics = {
                "mean_val_rmse": float(sum(rmse_values) / len(rmse_values)),
                "target_count": len(rmse_values),
            }
        result = save_model(
            model=None,
            name=name,
            metrics=metrics,
            version=1,
            local_path=str(model_path),
        )
        uploaded[name] = result
        print(f"{name}: {result}")

        if result.get("backend") != "hopsworks":
            raise RuntimeError(f"Model upload did not reach Hopsworks: {result}")

    print(json.dumps(uploaded, indent=2))


if __name__ == "__main__":
    main()
