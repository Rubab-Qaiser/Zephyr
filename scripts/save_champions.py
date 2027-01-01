"""Build and save the per-target champion table."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage import log_degradation


def build_champions(results):
    model_sections = (
        ("naive", results["naive_baseline"]),
        ("ridge", results["ridge"]),
        ("rf", results["rf"]),
        ("lstm", results["lstm"]),
    )
    sarimax = results.get("sarimax", {})
    rows = []

    for target in results["ridge"]:
        candidates = []
        for model_name, metrics in model_sections:
            value = metrics.get(target, {}).get("rmse")
            if value is not None:
                candidates.append((value, model_name))

        sarimax_metrics = sarimax.get(target, {})
        if sarimax_metrics.get("rmse") is not None:
            candidates.append((sarimax_metrics["rmse"], "sarimax"))

        rmse, champion = min(candidates)
        rows.append({
            "target": target,
            "champion_model": champion,
            "validation_rmse": float(rmse),
        })

    return pd.DataFrame(rows)


def save_champions(df):
    if os.getenv("HOPSWORKS_API_KEY"):
        try:
            import hopsworks

            project = hopsworks.login(
                api_key_value=os.getenv("HOPSWORKS_API_KEY")
            )
            fs = project.get_feature_store()
            fg = fs.get_or_create_feature_group(
                name="lahore_model_champions",
                version=1,
                primary_key=["target"],
                event_time=None,
                description="Per-target champion model comparison",
                online_enabled=False,
            )
            fg.insert(df, write_options={"wait_for_job": True})
            return {"status": "ok", "backend": "hopsworks"}
        except Exception as exc:
            reason = repr(exc)
            log_degradation("hopsworks_model_champions", reason)
            print(f"Hopsworks champions save failed: {reason}")

    local_path = Path("champions/lahore_model_champions.parquet")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(local_path, index=False)
    return {"status": "degraded", "backend": "local_parquet", "path": str(local_path)}


def main():
    results = json.loads(Path("training_results.json").read_text())
    champions = build_champions(results)
    print(champions.to_string(index=False))
    result = save_champions(champions)
    print("Storage result:", result)
    if result.get("backend") != "hopsworks":
        raise RuntimeError(f"Champion storage did not reach Hopsworks: {result}")


if __name__ == "__main__":
    main()
