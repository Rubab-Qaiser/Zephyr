"""Run the Drift Agent against real Hopsworks feature data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.drift_agent import drift_agent


def main():
    result = drift_agent({})
    print("data/model drift events:", len(result["drift_events"]))
    print(json.dumps(result["drift_events"], indent=2, default=str))
    print("retrain_requested:", result["retrain_requested"])


if __name__ == "__main__":
    main()
