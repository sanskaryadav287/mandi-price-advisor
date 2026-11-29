import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

H = list(range(1, 15))   # forecast horizons: 1 to 14 days

df = pd.read_csv("data/processed/features_rel.csv", parse_dates=["date"])

# Columns that are NOT inputs for the model (names, current price and targets)
non = ["date", "commodity", "market", "modal_price"] + [f"y_{h}" for h in H]
features = [c for c in df.columns if c not in non]


def make_model():
    return LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=0.03,
                         num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=42, verbose=-1)


def run_fold(test_start, test_end):
    """Train on data before test_start, then test on [test_start, test_end)."""
    test = df[(df["date"] >= test_start) & (df["date"] < test_end)]
    test = test.dropna(subset=[f"y_{h}" for h in H]).copy()

    cols = []
    for h in H:
        d = df.dropna(subset=[f"y_{h}"]).copy()
        d["ret"] = np.log(d[f"y_{h}"] / d["modal_price"])   # target: log change in price
        # Remove the last h days of training so the target does not touch the test period
        train = d[d["date"] < test_start - pd.Timedelta(days=h)]
        m = make_model().fit(train[features], train["ret"])
        cols.append(test["modal_price"].values * np.exp(m.predict(test[features])))

    pred = np.column_stack(cols)                       # predicted prices for 14 days
    actual = test[[f"y_{h}" for h in H]].values        # real prices for 14 days
    now = test["modal_price"].values                   # price on the decision day
    n = len(test)

    best = pred.argmax(axis=1)                         # best predicted day (0 to 13)
    expected_gain = pred.max(axis=1) / now - 1
    wait = expected_gain >= 0.03                       # wait only if 3%+ gain is expected

    days_waited = np.where(wait, best + 1, 0)
    sold_price = np.where(wait, actual[np.arange(n), best], now)

    return pd.DataFrame({
        "commodity": test["commodity"].values,
        "market": test["market"].values,
        "date": test["date"].values,
        "days_waited": days_waited,
        "gain_model": (sold_price / now - 1) * 100,
        "gain_wait7": (actual[:, 6] / now - 1) * 100,
        "gain_random": (actual.mean(axis=1) / now - 1) * 100,
    })


# Three tests: each year is tested using only the data before it
folds = [("2023", "2023-01-01", "2024-01-01"),
         ("2024", "2024-01-01", "2025-01-01"),
         ("2025", "2025-01-01", "2026-01-01")]

parts = []
for name, a, b in folds:
    r = run_fold(pd.Timestamp(a), pd.Timestamp(b))
    r["fold"] = name
    parts.append(r)
    print("Finished test year", name, "| rows:", len(r))

res = pd.concat(parts, ignore_index=True)
res.to_csv("data/processed/robust_results.csv", index=False)

pd.set_option("display.width", 200)

print("\n=== AVERAGE GAIN (%) BY TEST YEAR ===")
print(res.groupby("fold")[["gain_wait7", "gain_random", "gain_model"]].mean().round(2).to_string())


def summary(x):
    return pd.Series({
        "mean": x.mean(),
        "median": x.median(),
        "better_than_today_%": (x > 0).mean() * 100,
        "not_worse_%": (x >= 0).mean() * 100,
        "avg_loss_when_negative": x[x < 0].mean() if (x < 0).any() else 0.0,
        "worst_10%_cases": x.quantile(0.10),
    })


print("\n=== ALL YEARS TOGETHER ===")
table = pd.DataFrame({
    "Always wait 7 days": summary(res["gain_wait7"]),
    "Random day": summary(res["gain_random"]),
    "Model (3% rule)": summary(res["gain_model"]),
}).T
print(table.round(2).to_string())

print("\n=== NET GAIN (%) AFTER A STORAGE / SPOILAGE COST PER DAY WAITED ===")
print("(These cost values are only assumptions, used to test how sensitive the result is)")
rows = []
for c in [0, 0.2, 0.5, 1.0]:
    rows.append({
        "cost_%_per_day": c,
        "wait_7_days": (res["gain_wait7"] - c * 7).mean(),
        "random_day": (res["gain_random"] - c * 7.5).mean(),
        "model_rule": (res["gain_model"] - c * res["days_waited"]).mean(),
    })
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\n=== CROP-WISE NET GAIN (%) with 0.2% cost per day ===")
tmp = res.copy()
tmp["wait_7_days"] = tmp["gain_wait7"] - 0.2 * 7
tmp["random_day"] = tmp["gain_random"] - 0.2 * 7.5
tmp["model_rule"] = tmp["gain_model"] - 0.2 * tmp["days_waited"]
print(tmp.groupby("commodity")[["wait_7_days", "random_day", "model_rule"]].mean().round(2).to_string())

print("\nModel said 'wait' in", round((res["days_waited"] > 0).mean() * 100, 1), "% of cases")
print("Saved: data/processed/robust_results.csv")