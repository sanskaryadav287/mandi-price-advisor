import pandas as pd

# ---------- SETTINGS ----------
LAGS = [1, 2, 3, 7, 14, 21]
HORIZONS = list(range(1, 15))
MAX_FILL = 3      # sirf 3 din tak ke chhote gaps bharenge

MARKET_ID = {"Azadpur": 0, "Shahdara": 1, "Keshopur": 2}
CROP_ID = {"Tomato": 0, "Onion": 1, "Potato": 2}

df = pd.read_csv("data/raw/prices.csv", parse_dates=["date"])
weather = pd.read_csv("data/raw/weather.csv", parse_dates=["date"])
print("raw rows:", len(df))

# ---------- 1) Duplicates: ek din ki sab entries ka average ----------
df = (df.groupby(["date", "commodity", "market"], as_index=False)
        .agg(modal_price=("modal_price", "mean"), arrivals=("arrivals", "mean")))
print("duplicates merge ke baad:", len(df))


# ---------- 2) Sirf chhote gaps bharne wala function ----------
def fill_short_gaps(s, max_len):
    filled = s.interpolate(limit_area="inside")
    is_na = s.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    return filled.mask(is_na & (run_len > max_len))   # bade gaps khali rahenge


# ---------- 3) Weather ke rolling features ----------
weather = weather.sort_values(["market", "date"])
weather["rain7"] = weather.groupby("market")["rain"].transform(
    lambda s: s.rolling(7, min_periods=4).sum())
weather["temp7"] = weather.groupby("market")["temp"].transform(
    lambda s: s.rolling(7, min_periods=4).mean())

# ---------- 4) Har crop + mandi ke liye features ----------
frames = []
for (crop, mkt), g in df.groupby(["commodity", "market"]):
    g = g.set_index("date").sort_index()
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D", name="date")
    g = g.reindex(idx)                       # har din ki ek row (missing din NaN)

    g["modal_price"] = fill_short_gaps(g["modal_price"], MAX_FILL)
    g["arrivals"] = fill_short_gaps(g["arrivals"], MAX_FILL)
    p = g["modal_price"]

    for l in LAGS:                           # pichle dinon ka price
        g[f"lag_{l}"] = p.shift(l)
    g["roll7"] = p.rolling(7, min_periods=4).mean()
    g["roll14"] = p.rolling(14, min_periods=8).mean()
    g["std7"] = p.rolling(7, min_periods=4).std()

    g["arr_lag1"] = g["arrivals"].shift(1)
    g["arr_roll7"] = g["arrivals"].rolling(7, min_periods=4).mean()

    g["dow"] = g.index.dayofweek             # hafte ka din
    g["month"] = g.index.month
    g["doy"] = g.index.dayofyear             # saal ka din

    for h in HORIZONS:                       # target: h din baad ka price
        g[f"y_{h}"] = p.shift(-h)

    g["commodity"], g["market"] = crop, mkt
    frames.append(g.reset_index())

data = pd.concat(frames, ignore_index=True)
data = data.dropna(subset=["modal_price"])   # jin dinon ka price nahi, unhe hatao

# ---------- 5) Weather jodo aur ID lagao ----------
data = data.merge(weather[["date", "market", "temp", "rain", "rain7", "temp7"]],
                  on=["date", "market"], how="left")
data["market_id"] = data["market"].map(MARKET_ID)
data["crop_id"] = data["commodity"].map(CROP_ID)

data.to_csv("data/processed/features.csv", index=False)

# ---------- Summary ----------
print("\nFINAL shape:", data.shape)
print("Date range:", data["date"].min().date(), "->", data["date"].max().date())
print("\nRows per crop + mandi:")
print(data.groupby(["commodity", "market"]).size())
print("\nMissing values (kuch columns):")
cols = ["modal_price", "arrivals", "lag_7", "lag_21", "roll14", "rain7", "y_7", "y_14"]
print(data[cols].isna().sum())