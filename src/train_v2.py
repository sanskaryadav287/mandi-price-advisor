import os
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

HORIZONS = list(range(1, 15))
df = pd.read_csv("data/processed/features.csv", parse_dates=["date"])
p = df["modal_price"]

# ---------- relative (scale-free) features ----------
rel = pd.DataFrame(index=df.index)
for l in [1, 2, 3, 7, 14, 21]:
    rel[f"r_lag{l}"] = df[f"lag_{l}"] / p - 1        # pichle dinon ka price, aaj ke muqable
rel["r_roll7"] = df["roll7"] / p - 1
rel["r_roll14"] = df["roll14"] / p - 1
rel["r_std7"] = df["std7"] / p                       # utaar-chadhaav (% me)
rel["arr_ratio"] = df["arr_lag1"] / df["arr_roll7"]  # aamad aam se zyada ya kam
rel["log_price"] = np.log(p)
for c in ["dow", "month", "doy", "temp", "rain", "rain7", "temp7", "market_id", "crop_id"]:
    rel[c] = df[c]
rel = rel.replace([np.inf, -np.inf], np.nan)
features = list(rel.columns)

keep = ["date", "commodity", "market", "modal_price"] + [f"y_{h}" for h in HORIZONS]
data = pd.concat([df[keep], rel], axis=1)
data.to_csv("data/processed/features_rel.csv", index=False)

cutoff = data["date"].quantile(0.85)
print("features:", len(features), "| cutoff:", cutoff.date())


def make_model():
    return LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=0.03,
                         num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=42, verbose=-1)


def mape(y, q):
    return float(np.mean(np.abs((y - q) / y)) * 100)


def direction_acc(y, now, q):
    a, b = np.sign(y - now), np.sign(q - now)
    m = a != 0
    return float((a[m] == b[m]).mean() * 100)


rows, detail, final_models, mae_by_h = [], [], {}, {}
for h in HORIZONS:
    tgt = f"y_{h}"
    d = data.dropna(subset=[tgt]).copy()
    d["ret"] = np.log(d[tgt] / d["modal_price"])          # target: % badlav (log)

    train = d[d["date"] < cutoff - pd.Timedelta(days=h)]
    test = d[d["date"] >= cutoff].copy()

    m = make_model().fit(train[features], train["ret"])
    test["pred"] = test["modal_price"] * np.exp(m.predict(test[features]))
    test["naive"] = test["modal_price"]

    y = test[tgt]
    rows.append({
        "horizon": h,
        "MAE_naive": mean_absolute_error(y, test["naive"]),
        "MAE_model": mean_absolute_error(y, test["pred"]),
        "MAPE_naive": mape(y, test["naive"]),
        "MAPE_model": mape(y, test["pred"]),
        "direction_%": direction_acc(y, test["modal_price"], test["pred"]),
        "test_rows": len(test),
    })
    mae_by_h[h] = rows[-1]["MAE_model"]

    if h in (7, 14):
        for (c, mk), g in test.groupby(["commodity", "market"]):
            detail.append({"horizon": h, "commodity": c, "market": mk, "n": len(g),
                           "MAE_naive": mean_absolute_error(g[tgt], g["naive"]),
                           "MAE_model": mean_absolute_error(g[tgt], g["pred"])})

    final_models[h] = make_model().fit(d[features], d["ret"])   # app ke liye: poore data par

res = pd.DataFrame(rows)
res["improve_%"] = (1 - res["MAE_model"] / res["MAE_naive"]) * 100
res.to_csv("data/processed/results_v2.csv", index=False)
det = pd.DataFrame(detail)
det["improve_%"] = (1 - det["MAE_model"] / det["MAE_naive"]) * 100
det.to_csv("data/processed/results_detail_v2.csv", index=False)

os.makedirs("models", exist_ok=True)
joblib.dump({"models": final_models, "features": features, "mae": mae_by_h,
             "cutoff": cutoff, "mode": "relative"}, "models/bundle_v2.joblib")

pd.set_option("display.width", 200)
print("\n=== HORIZON-WISE (test data) ===")
print(res[res["horizon"].isin([1, 3, 7, 10, 14])].round(1).to_string(index=False))
print("\n=== CROP + MANDI WISE ===")
print(det.round(1).to_string(index=False))
print("\nsaved: models/bundle_v2.joblib")