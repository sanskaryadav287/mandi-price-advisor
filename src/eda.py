import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # save the figures without opening windows
import matplotlib.pyplot as plt

os.makedirs("report_figures", exist_ok=True)

df = pd.read_csv("data/raw/prices.csv", parse_dates=["date"])
# One row per day, crop and mandi (average of duplicate entries)
df = df.groupby(["date", "commodity", "market"], as_index=False).agg(
    modal_price=("modal_price", "mean"), arrivals=("arrivals", "mean"))
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
crops = ["Tomato", "Onion", "Potato"]

# ---------- Summary table ----------
stats = df.groupby("commodity")["modal_price"].agg(["count", "mean", "std", "min", "max"]).round(1)
stats["variation_%"] = (stats["std"] / stats["mean"] * 100).round(1)   # how much the price moves
stats.to_csv("report_figures/summary_stats.csv")
print(stats)

# ---------- Figure 1: monthly average price of each crop ----------
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for ax, crop in zip(axes, crops):
    d = df[df["commodity"] == crop]
    for mkt, g in d.groupby("market"):
        m = g.set_index("date")["modal_price"].resample("MS").mean()
        ax.plot(m.index, m.values, label=mkt)       # gaps in the data show as breaks
    ax.set_title(f"{crop}: monthly average modal price")
    ax.set_ylabel("Rs per quintal")
    ax.legend()
plt.tight_layout()
plt.savefig("report_figures/01_price_trend.png", dpi=150)
plt.close()

# ---------- Figure 2: seasonality (price by calendar month, 100 = yearly average) ----------
fig, ax = plt.subplots(figsize=(10, 5))
for crop in crops:
    d = df[df["commodity"] == crop]
    idx = d.groupby("month")["modal_price"].mean() / d["modal_price"].mean() * 100
    ax.plot(idx.index, idx.values, marker="o", label=crop)
ax.axhline(100, color="grey", linestyle="--")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Month")
ax.set_ylabel("Price index (100 = average)")
ax.set_title("Seasonal pattern of prices")
ax.legend()
plt.tight_layout()
plt.savefig("report_figures/02_seasonality.png", dpi=150)
plt.close()

# ---------- Figure 3: arrivals vs price ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, crop in zip(axes, crops):
    d = df[(df["commodity"] == crop) & (df["arrivals"] > 0)]
    for mkt, g in d.groupby("market"):
        ax.scatter(g["arrivals"], g["modal_price"], s=6, alpha=0.3, label=mkt)
    ax.set_xscale("log")
    ax.set_title(crop)
    ax.set_xlabel("Arrivals (tonnes, log scale)")
    ax.set_ylabel("Modal price (Rs/quintal)")
    ax.legend()
plt.tight_layout()
plt.savefig("report_figures/03_arrivals_vs_price.png", dpi=150)
plt.close()

# ---------- Figure 4: how much data we have (percent of days) ----------
cov = df.groupby(["commodity", "market", "year"]).size().unstack("year").fillna(0)
days = {y: (366 if y % 4 == 0 else 365) for y in cov.columns}
days[2026] = 332                      # data goes only up to 28 Nov 2026
cov = cov.div(pd.Series(days), axis=1) * 100
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(cov.values, aspect="auto", cmap="YlGn", vmin=0, vmax=100)
ax.set_xticks(range(len(cov.columns)))
ax.set_xticklabels(cov.columns)
ax.set_yticks(range(len(cov)))
ax.set_yticklabels([f"{c} - {m}" for c, m in cov.index])
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        ax.text(j, i, f"{cov.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, label="% of days with data")
ax.set_title("Data coverage by year")
plt.tight_layout()
plt.savefig("report_figures/04_data_coverage.png", dpi=150)
plt.close()

# ---------- Figure 5: model error vs baseline ----------
res = pd.read_csv("data/processed/results_v2.csv")
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(res["horizon"], res["MAE_naive"], marker="o", label="Baseline (today's price)")
ax.plot(res["horizon"], res["MAE_model"], marker="o", label="LightGBM model")
ax.set_xlabel("Forecast horizon (days)")
ax.set_ylabel("Mean absolute error (Rs/quintal)")
ax.set_title("Forecast error: model vs baseline")
ax.legend()
plt.tight_layout()
plt.savefig("report_figures/05_model_vs_baseline.png", dpi=150)
plt.close()

# ---------- Figure 6: selling strategies in 3 test years ----------
r = pd.read_csv("data/processed/robust_results.csv")
t = r.groupby("fold")[["gain_wait7", "gain_random", "gain_model"]].mean()
t.columns = ["Always wait 7 days", "Random day", "Model (3% rule)"]
ax = t.plot(kind="bar", figsize=(9, 5))
ax.set_xlabel("Test year")
ax.set_ylabel("Average gain compared to selling today (%)")
ax.set_title("Selling strategies")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("report_figures/06_selling_strategies.png", dpi=150)
plt.close()

print("\nSaved 6 figures in the folder: report_figures")