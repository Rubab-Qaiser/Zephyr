"""
Training pipeline for Lahore weather forecasting.
Stage 1-4: load, join, lag features, time split, naive baseline.
"""
import json
import numpy as np
import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env") 
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from storage import get_feature_group_df

# ---------- Config ----------
CONTINUOUS_TARGETS = [
    "temperature_24h_ahead",
    "humidity_24h_ahead",
    "wind_speed_24h_ahead",
    "wind_direction_sin_24h_ahead",
    "wind_direction_cos_24h_ahead",
    "precipitation_amount_24h_ahead",
    "uv_index_24h_ahead",
    "aqi_24h_ahead",
    "pm2_5_24h_ahead",
    "pm10_24h_ahead",
]
BINARY_TARGET = "precipitation_occurred_24h_ahead"

FEATURE_BASE = [
    "temperature", "humidity", "wind_speed", "wind_direction",
    "precipitation_amount", "precipitation_probability", "uv_index",
    "aqi", "pm2_5", "pm10",
]

def add_circular_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    radians = np.deg2rad(df["wind_direction"])
    df["wind_direction_sin"] = np.sin(radians)
    df["wind_direction_cos"] = np.cos(radians)
    return df

def load_and_join():
    features = get_feature_group_df("lahore_weather_features", version=3)
    targets = get_feature_group_df("lahore_weather_targets", version=2)
    df = features.merge(targets, on="timestamp", how="inner")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_circular_wind_features(df)
    for col in FEATURE_BASE:
        if col in df.columns:
            df[f"{col}_lag_24h"] = df[col].shift(24)
            df[f"{col}_lag_48h"] = df[col].shift(48)
            df[f"{col}_lag_168h"] = df[col].shift(168)

    for col in ("wind_direction_sin", "wind_direction_cos"):
        df[f"{col}_lag_24h"] = df[col].shift(24)
        df[f"{col}_lag_48h"] = df[col].shift(48)
        df[f"{col}_lag_168h"] = df[col].shift(168)
        df["wind_direction_sin_lag_24h"] = np.sin(np.radians(df["wind_direction"].shift(24)))
        df["wind_direction_cos_lag_24h"] = np.cos(np.radians(df["wind_direction"].shift(24)))

    df["temperature_rolling_mean_24h"] = df["temperature"].rolling(24).mean()
    df["aqi_rolling_mean_24h"] = df["aqi"].rolling(24).mean()
    df["pm2_5_rolling_mean_24h"] = df["pm2_5"].rolling(24).mean()

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    return df

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": None, "mae": None, "r2": None, "n": 0}
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }

if __name__ == "__main__":
    print("Loading features + targets...")
    df = load_and_join()
    print(f"Joined rows: {len(df)}, range: {df['timestamp'].min()} -> {df['timestamp'].max()}")

    df = add_features(df)

    rolling_check_idx = 24
    rolling_actual = df.loc[rolling_check_idx, "temperature_rolling_mean_24h"]
    rolling_expected = df.loc[
        rolling_check_idx - 23:rolling_check_idx, "temperature"
    ].mean()
    print(
        f"Rolling check at {df.loc[rolling_check_idx, 'timestamp']}: "
        f"actual={rolling_actual:.3f}, expected_past_24h={rolling_expected:.3f}"
    )
    if not np.isclose(rolling_actual, rolling_expected):
        raise RuntimeError("temperature rolling mean is not backward-looking")

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()
    print(f"Train rows: {len(train_df)} ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()})")
    print(f"Val rows:   {len(val_df)} ({val_df['timestamp'].min()} -> {val_df['timestamp'].max()})")

    # Naive baseline: prediction = value from 24h ago
    naive_results = {}
    for target in CONTINUOUS_TARGETS:
        base = target.replace("_24h_ahead", "")
        lag_col = f"{base}_lag_24h"
        if lag_col not in val_df.columns:
            print(f"WARN: missing lag column {lag_col}")
            continue
        naive_results[target] = evaluate(val_df[target], val_df[lag_col])

    # Binary target class balance
    binary_balance = val_df[BINARY_TARGET].value_counts(dropna=False).to_dict()

    results = {
        "naive_baseline": naive_results,
        "binary_class_balance_val": binary_balance,
    }
    previous_results_path = Path("training_results.json")
    if previous_results_path.exists():
        try:
            previous_results = json.loads(previous_results_path.read_text())
            if "sarimax" in previous_results:
                results["sarimax"] = previous_results["sarimax"]
        except (json.JSONDecodeError, OSError):
            pass

    print("\n--- Naive baseline (validation) ---")
    for k, v in naive_results.items():
        print(f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} R2={v['r2']:.3f} n={v['n']}")
    print("\nBinary class balance (validation):", binary_balance)

    TARGET_SET = set(CONTINUOUS_TARGETS + [BINARY_TARGET])
    FEATURE_COLS = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in TARGET_SET
        and c != "timestamp"
        and not c.endswith("_24h_ahead")
        and df[c].notna().any()
    ]
#stage 5
    X_train = train_df[FEATURE_COLS].fillna(0)
    y_train = train_df[CONTINUOUS_TARGETS]
    X_val = val_df[FEATURE_COLS].fillna(0)
    y_val = val_df[CONTINUOUS_TARGETS]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_val)

    ridge_results = {}
    for i, target in enumerate(CONTINUOUS_TARGETS):
        ridge_results[target] = evaluate(y_val[target], ridge_pred[:, i])

    print("\n--- Ridge (validation) ---")
    for k, v in ridge_results.items():
        naive_rmse = naive_results[k]["rmse"]
        improvement = (
            (naive_rmse - v["rmse"]) / naive_rmse * 100
            if naive_rmse
            else None
        )
        metric_text = (
            f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} "
            f"R2={v['r2']:.3f}"
        )
        if improvement is not None:
            metric_text += f" (vs naive: {improvement:+.1f}%)"
        print(metric_text)

    results["ridge"] = ridge_results
    results["ridge_feature_columns"] = FEATURE_COLS

    #stage 6
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
        )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_val)
    rf_results = {}
    for i, target in enumerate(CONTINUOUS_TARGETS):
        rf_results[target] = evaluate(y_val[target], rf_pred[:, i])
    results["rf"] = rf_results

    print("\n--- RandomForest (validation) ---")
    for k, v in rf_results.items():
        naive_rmse = naive_results[k]["rmse"]
        ridge_rmse = ridge_results[k]["rmse"]
        vs_naive = (naive_rmse - v["rmse"]) / naive_rmse * 100
        vs_ridge = (ridge_rmse - v["rmse"]) / ridge_rmse * 100
        print(f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} R2={v['r2']:.3f} "
              f"(vs naive: {vs_naive:+.1f}%, vs Ridge: {vs_ridge:+.1f}%)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    SHAP_SAMPLE = min(500, len(X_val))
    X_shap = X_val.iloc[:SHAP_SAMPLE].fillna(0)
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_shap)
    shap_summaries = {}
    os.makedirs("models", exist_ok=True)

    if isinstance(shap_values, list):
        target_shap_values = shap_values
    elif np.ndim(shap_values) == 3:
        target_shap_values = [
            shap_values[:, :, i] for i in range(shap_values.shape[2])
        ]
    else:
        target_shap_values = [shap_values]

    for i, target in enumerate(CONTINUOUS_TARGETS):
        if i >= len(target_shap_values):
            break
        values = target_shap_values[i]
        mean_abs = np.abs(values).mean(axis=0)
        feature_importance = sorted(
            zip(FEATURE_COLS, mean_abs),
            key=lambda item: item[1],
            reverse=True,
        )
        shap_summaries[target] = [
            {"feature": feature, "mean_abs_shap": float(score)}
            for feature, score in feature_importance[:15]
        ]

        if target in {
            "aqi_24h_ahead",
            "temperature_24h_ahead",
            "pm2_5_24h_ahead",
        }:
            plt.figure()
            shap.summary_plot(
                values,
                X_shap,
                show=False,
                max_display=15,
            )
            plt.title(f"SHAP summary - {target}")
            plt.tight_layout()
            plt.savefig(
                f"models/shap_summary_{target}.png",
                bbox_inches="tight",
                dpi=100,
            )
            plt.close()

    results["shap_rf"] = shap_summaries
    print(f"SHAP RF summaries saved for {len(shap_summaries)} targets")

    # STAGE 6B: Logistic Regression for binary target
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    X_train_bin = train_df[FEATURE_COLS].fillna(0)
    y_train_bin = train_df[BINARY_TARGET]
    X_val_bin = val_df[FEATURE_COLS].fillna(0)
    y_val_bin = val_df[BINARY_TARGET]

    pipeline = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    pipeline.fit(X_train_bin, y_train_bin)
    clf_pred = pipeline.predict(X_val_bin)
    clf_proba = pipeline.predict_proba(X_val_bin)[:, 1]

    clf_results = {
        "accuracy": float(accuracy_score(y_val_bin, clf_pred)),
        "f1": float(f1_score(y_val_bin, clf_pred)),
        "auc": float(roc_auc_score(y_val_bin, clf_proba)),
        "positive_rate_val": float(y_val_bin.mean()),
        "positive_rate_pred": float(clf_pred.mean()),
    }
    results["logistic_classifier"] = clf_results

    print("\n--- LogisticRegression (precipitation_occurred, validation) ---")
    print(clf_results)

#STAGE 7
    import numpy as np
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping

    SEQ_LEN = 24

    def make_sequences(X, y, seq_len=SEQ_LEN):
        """Build (samples, seq_len, features) arrays. y is the target at the row after the sequence."""
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        Xs, ys = [], []
        for i in range(seq_len, len(X_arr)):
            Xs.append(X_arr[i - seq_len:i])
            ys.append(y_arr[i])
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_val_scaled = x_scaler.transform(X_val)
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)

    X_train_seq, y_train_seq = make_sequences(X_train_scaled, y_train_scaled)
    X_val_seq, y_val_seq = make_sequences(X_val_scaled, y_val_scaled)

    print(f"LSTM train sequences: {X_train_seq.shape}, val: {X_val_seq.shape}")

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, X_train_seq.shape[2])),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(y_train_seq.shape[1]),
        ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    history = model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=15,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1,
        )

    lstm_pred_scaled = model.predict(X_val_seq)
    lstm_pred = y_scaler.inverse_transform(lstm_pred_scaled)
    y_val_original = y_scaler.inverse_transform(y_val_seq)

    lstm_results = {}
    for i, target in enumerate(CONTINUOUS_TARGETS):
        lstm_results[target] = evaluate(y_val_original[:, i], lstm_pred[:, i])

    results["lstm"] = lstm_results

    print("\n--- LSTM (validation) ---")
    for k, v in lstm_results.items():
        naive_rmse = naive_results[k]["rmse"]
        rf_rmse = rf_results[k]["rmse"]
        vs_naive = (naive_rmse - v["rmse"]) / naive_rmse * 100
        vs_rf = (rf_rmse - v["rmse"]) / rf_rmse * 100
        print(f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} R2={v['r2']:.3f} "
              f"(vs naive: {vs_naive:+.1f}%, vs RF: {vs_rf:+.1f}%)")

#Stage 8: SARIMAX
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings
    warnings.filterwarnings("ignore")

    SARIMAX_TRAIN_DAYS = 90
    SARIMAX_VAL_DAYS = 30
    SARIMAX_SEASONAL = (1, 0, 0, 24)
    SARIMAX_OFFSET = 24

    sarimax_train = train_df.tail(SARIMAX_TRAIN_DAYS * 24).copy()
    sarimax_val = val_df.head(SARIMAX_VAL_DAYS * 24).copy()

    assert sarimax_train["timestamp"].max() < sarimax_val["timestamp"].min(), (
        "SARIMAX train/validation overlap"
    )
    print(
        f"SARIMAX train: {sarimax_train['timestamp'].min()} -> "
        f"{sarimax_train['timestamp'].max()}"
    )
    print(
        f"SARIMAX val:   {sarimax_val['timestamp'].min()} -> "
        f"{sarimax_val['timestamp'].max()}"
    )

    sarimax_results = {}
    for target in CONTINUOUS_TARGETS:
        base = target.replace("_24h_ahead", "")
        if base not in sarimax_train.columns:
            print(f"SARIMAX skip {target}: no base column {base}")
            sarimax_results[target] = {
                "rmse": None,
                "mae": None,
                "r2": None,
                "n": 0,
                "note": "no_base_series",
            }
            continue

        series = pd.Series(
            sarimax_train[base].dropna().values,
            index=pd.DatetimeIndex(
                sarimax_train.loc[
                    sarimax_train[base].notna(), "timestamp"
                ]
            ),
            name=base,
        )
        if len(series) < 100:
            print(f"SARIMAX skip {target}: too few points ({len(series)})")
            sarimax_results[target] = {
                "rmse": None,
                "mae": None,
                "r2": None,
                "n": 0,
                "note": "too_few_points",
            }
            continue

        try:
            model = SARIMAX(
                series,
                order=(1, 1, 1),
                seasonal_order=SARIMAX_SEASONAL,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False)

            steps = len(sarimax_val) + SARIMAX_OFFSET
            forecast = fit.forecast(steps=steps).values
            y_true = sarimax_val[target].values
            y_pred = forecast[
                SARIMAX_OFFSET:SARIMAX_OFFSET + len(sarimax_val)
            ]

            sarimax_results[target] = evaluate(y_true, y_pred)
        except Exception as e:
            print(f"SARIMAX failed for {target}: {e}")
            sarimax_results[target] = {
                "rmse": None,
                "mae": None,
                "r2": None,
                "n": 0,
                "note": f"error: {e}",
            }

    results["sarimax"] = sarimax_results

    print("\n--- SARIMAX (validation, last 30 days) ---")
    for k, v in sarimax_results.items():
        if v["rmse"] is None:
            print(f"{k:40s} SKIPPED/FAILED ({v.get('note', '')})")
            continue
        naive_rmse = naive_results[k]["rmse"]
        vs_naive = (
            (naive_rmse - v["rmse"]) / naive_rmse * 100
            if naive_rmse
            else 0
        )
        print(f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} R2={v['r2']:.3f} "
              f"(vs naive: {vs_naive:+.1f}%, n={v['n']})")

    """

    with open("training_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    import joblib

    os.makedirs("models", exist_ok=True)
    joblib.dump(ridge, "models/ridge_multioutput.joblib")
    joblib.dump(rf, "models/rf_multioutput.joblib")
    joblib.dump(model, "models/lstm_multioutput.joblib")
    joblib.dump(pipeline, "models/logistic_classifier.joblib")