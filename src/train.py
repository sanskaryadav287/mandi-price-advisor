import os
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

HORIZONS = list(range(1, 15))
df = pd.read_csv("data/processed/features.csv", parse_dates=["date"])

# model ko jo columns dene hain (target aur naam wale columns chhodkar)
drop = ["date", "commodity", "market"] + [f"y_{h}" for h in HORIZONS]
features = [c for c in df.columns if c not in drop]
print("features:", len(features))

# time-based split: purana data train, naya data test
cutoff = df["date"].quantile(0.85)
print("train/test cutoff:", cutoff.date())


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def make_model():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                         min_child_samples=20, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, random_state=42, verbose=-1)


rows, detail, final_models, mae_by_h = [], [], {}, {}

for h in HORIZONS:
    tgt = f"y_{h}"
    d = df.dropna(subset=[tgt])

    # leakage rokne ke liye train me cutoff se h din pehle tak ki rows
    train = d[d["date"] < cutoff - pd.Timedelta(days=h)]
    test = d[d["date"] >= cutoff].copy()

    m = make_model().fit(train[features], train[tgt])
    test["pred"] = m.predict(test[features])
    test["naive"] = test["modal_price"]                              # baseline 1: aaj = kal
    test["ma7"] = test["roll7"].fillna(test["modal_price"])          # baseline 2: 7 din ka average

    y = test[tgt]
    rows.append({
        "horizon": h,
        "MAE_naive": mean_absolute_error(y, test["naive"]),
        "MAE_ma7": mean_absolute_error(y, test["ma7"]),
        "MAE_model": mean_absolute_error(y, test["pred"]),
        "RMSE_model": float(np.sqrt(mean_squared_error(y, test["pred"]))),
        "MAPE_naive": mape(y, test["naive"]),
        "MAPE_model": mape(y, test["pred"]),
        "test_rows": len(test),
    })
    mae_by_h[h] = rows[-1]["MAE_model"]

    if h in (7, 14):
        for (c, mk), g in test.groupby(["commodity", "market"]):
            detail.append({"horizon": h, "commodity": c, "market": mk, "n": len(g),
                           "MAE_naive": mean_absolute_error(g[tgt], g["naive"]),
                           "MAE_model": mean_absolute_error(g[tgt], g["pred"])})

    # app ke liye final model: saare available data par train
    final_models[h] = make_model().fit(d[features], d[tgt])

res = pd.DataFrame(rows)
res["improve_%"] = (1 - res["MAE_model"] / res["MAE_naive"]) * 100
os.makedirs("models", exist_ok=True)
res.to_csv("data/processed/results.csv", index=False)

det = pd.DataFrame(detail)
det["improve_%"] = (1 - det["MAE_model"] / det["MAE_naive"]) * 100
det.to_csv("data/processed/results_detail.csv", index=False)

joblib.dump({"models": final_models, "features": features,
             "mae": mae_by_h, "cutoff": cutoff}, "models/bundle.joblib")

pd.set_option("display.width", 200)
print("\n=== HORIZON-WISE RESULT (test data) ===")
print(res[res["horizon"].isin([1, 3, 7, 10, 14])].round(1).to_string(index=False))
print("\n=== CROP + MANDI WISE (7 aur 14 din) ===")
print(det.round(1).to_string(index=False))
print("\nmodel saved: models/bundle.joblib")