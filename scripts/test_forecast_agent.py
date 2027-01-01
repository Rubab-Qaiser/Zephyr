"""Standalone integration test for the Forecast Agent."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.forecast_agent import CONTINUOUS_TARGETS, forecast_agent


def main():
    state = forecast_agent({
        "run_id": "test-forecast-agent",
        "timestamp": None,
    })
    missing = [
        target
        for target in CONTINUOUS_TARGETS
        if target not in state["forecasts"]
    ]
    if missing:
        raise RuntimeError(f"Missing forecasts: {missing}")

    print("Forecast timestamp:", state["forecast_timestamp"])
    print("Forecasts:")
    for target in CONTINUOUS_TARGETS:
        print(
            f"{target}: {state['forecasts'][target]:.3f} "
            f"({state['model_used'][target]})"
        )
    print("Forecast storage:", state["forecast_storage"])
    print("Ledger rows:", len(state["forecast_ledger_rows"]))

    if state["forecast_storage"].get("backend") != "hopsworks":
        raise RuntimeError(
            f"Forecast ledger did not reach Hopsworks: "
            f"{state['forecast_storage']}"
        )

    print(json.dumps(state["forecast_ledger_rows"], indent=2, default=str))


if __name__ == "__main__":
    main()
