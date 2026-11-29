import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

H = list(range(1, 15))   # forecast horizons: 1 to 14 days

df = pd.read_csv("data/processed/features_rel.csv", parse_dates=["date"])

# Columns that are NOT inputs for the model (names, current price and targets)
non = ["date", "commodity", "market", "modal_price"] + [f"y_{h}" for h in H]
features = [c for c in df.columns if c not in non]

# Time based split: old data for training, new data for testing
cutoff = df["date"].quantile(0.85)


def make_model():
    return LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=0.03,
                         num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=42, verbose=-1)


# Keep only test rows that have the real prices of all next 14 days
test = df[df["date"] >= cutoff].dropna(subset=[f"y_{h}" for h in H]).copy()
print("Test rows:", len(test))

# Train one model for each horizon, using only the training period (no data leakage)
cols = []
for h in H:
    d = df.dropna(subset=[f"y_{h}"]).copy()
    d["ret"] = np.log(d[f"y_{h}"] / d["modal_price"])   # target: log change in price
    train = d[d["date"] < cutoff - pd.Timedelta(days=h)]
    m = make_model().fit(train[features], train["ret"])
    # Convert the predicted change back into a price
    cols.append(test["modal_price"].values * np.exp(m.predict(test[features])))

pred = np.column_stack(cols)                         # predicted prices for 14 days
actual = test[[f"y_{h}" for h in H]].values          # real prices for 14 days
now = test["modal_price"].values                     # price on the day of decision
n = len(test)

best = pred.argmax(axis=1)                           # day with the highest predicted price
gain_pred = pred.max(axis=1) / now - 1               # gain that the model expects


def gain(sold_price):
    # Percent gain compared to selling today
    return (sold_price / now - 1) * 100


# Compare different selling strategies
g = {
    "1. Sell today": np.zeros(n),
    "2. Always wait 7 days": gain(actual[:, 6]),
    "3. Average day (random choice)": gain(actual.mean(axis=1)),
    "4. Model: best predicted day": gain(actual[np.arange(n), best]),
}

# Strategy 5: wait only if the model expects at least 3% gain, otherwise sell today
wait3 = np.where(gain_pred >= 0.03, actual[np.arange(n), best], now)
g["5. Model: wait only if 3%+ gain expected"] = gain(wait3)

# Strategy 6: oracle knows the future, so it is only an upper limit
g["6. Oracle (upper limit, not possible in real life)"] = gain(actual.max(axis=1))

res = pd.DataFrame(g)
res["commodity"] = test["commodity"].values

print("\n=== AVERAGE GAIN (%) compared to selling today ===")
print(res.drop(columns="commodity").mean().round(2).to_string())

print("\n=== CROP-WISE AVERAGE GAIN (%) ===")
print(res.groupby("commodity").mean().round(2).T.to_string())

# How often was the model's chosen day really better than today?
hit = (actual[np.arange(n), best] > now).mean() * 100
wait_rate = (gain_pred >= 0.03).mean() * 100
print(f"\nModel's chosen day was better than today: {hit:.1f}% of the time")
print(f"In the 3% rule, the model said 'wait': {wait_rate:.1f}% of the time")
print(f"Real price after 7 days was higher than today: {(actual[:, 6] > now).mean() * 100:.1f}% of the time")

res.to_csv("data/processed/window_results.csv", index=False)
print("\nSaved: data/processed/window_results.csv")