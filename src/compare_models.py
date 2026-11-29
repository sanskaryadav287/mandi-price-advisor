import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

H = list(range(1, 15))   # forecast horizons: 1 to 14 days

df = pd.read_csv("data/processed/features_rel.csv", parse_dates=["date"])

# Columns that are NOT inputs for the model (names, current price and targets)
non = ["date", "commodity", "market", "modal_price"] + [f"y_{h}" for h in H]
features = [c for c in df.columns if c not in non]

# Time based split: old data for training, new data for testing
cutoff = df["date"].quantile(0.85)
print("Train/test cutoff:", cutoff.date())


def make_lgbm():
    return LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=0.03,
                         num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=42, verbose=-1)


def make_xgb():
    return XGBRegressor(objective="reg:absoluteerror", n_estimators=250, learning_rate=0.03,
                        max_depth=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
                        random_state=42, n_jobs=-1)


def direction(y, now, p):
    # How often the model correctly says "price goes up" or "price goes down"
    a, b = np.sign(y - now), np.sign(p - now)
    keep = a != 0
    return float((a[keep] == b[keep]).mean() * 100)


rows = []
for h in H:
    tgt = f"y_{h}"
    d = df.dropna(subset=[tgt]).copy()
    d["ret"] = np.log(d[tgt] / d["modal_price"])          # target: log change in price

    # Remove the last h days of training so the target does not touch the test period
    train = d[d["date"] < cutoff - pd.Timedelta(days=h)]
    test = d[d["date"] >= cutoff].copy()

    y = test[tgt].values
    now = test["modal_price"].values
    row = {"horizon": h}

    # Baseline 1: tomorrow's price = today's price
    row["MAE_naive"] = mean_absolute_error(y, now)
    # Baseline 2: average of the last 7 days
    ma7 = now * (1 + test["r_roll7"].fillna(0).values)
    row["MAE_ma7"] = mean_absolute_error(y, ma7)

    for name, make in [("LightGBM", make_lgbm), ("XGBoost", make_xgb)]:
        m = make().fit(train[features], train["ret"])
        p = now * np.exp(m.predict(test[features]))      # change the prediction back into a price
        row[f"MAE_{name}"] = mean_absolute_error(y, p)
        row[f"dir_{name}"] = direction(y, now, p)
    rows.append(row)

res = pd.DataFrame(rows)
res.to_csv("data/processed/model_comparison.csv", index=False)

pd.set_option("display.width", 200)
print("\n=== MAE (Rs per quintal): lower is better ===")
print(res[res["horizon"].isin([1, 3, 7, 10, 14])]
      [["horizon", "MAE_naive", "MAE_ma7", "MAE_LightGBM", "MAE_XGBoost"]].round(1).to_string(index=False))

print("\n=== Direction accuracy (%): how often up/down is predicted correctly ===")
print(res[res["horizon"].isin([1, 3, 7, 10, 14])]
      [["horizon", "dir_LightGBM", "dir_XGBoost"]].round(1).to_string(index=False))

print("\n=== AVERAGE OVER ALL 14 HORIZONS ===")
print(res[["MAE_naive", "MAE_ma7", "MAE_LightGBM", "MAE_XGBoost",
           "dir_LightGBM", "dir_XGBoost"]].mean().round(2).to_string())
print("\nSaved: data/processed/model_comparison.csv")