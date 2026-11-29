import requests
import pandas as pd

# Delhi mandis (approximate coordinates)
MARKETS = {
    "Azadpur": (28.71, 77.17),
    "Shahdara": (28.67, 77.29),
    "Keshopur": (28.67, 77.09),
}

START = "2021-01-01"
ARCHIVE_END = "2026-11-22"   # the archive API is a few days behind today
LAST_DAY = "2026-11-28"      # last day we need (latest price date)
VARS = "temperature_2m_mean,precipitation_sum"


def to_frame(d):
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp": d["temperature_2m_mean"],
        "rain": d["precipitation_sum"],
    })


def get_archive(lat, lon):
    # Full history, from 2021 up to a few days ago
    url = "https://archive-api.open-meteo.com/v1/archive"
    p = {"latitude": lat, "longitude": lon, "start_date": START,
         "end_date": ARCHIVE_END, "daily": VARS, "timezone": "Asia/Kolkata"}
    r = requests.get(url, params=p, timeout=60)
    r.raise_for_status()
    return to_frame(r.json()["daily"])


def get_recent(lat, lon):
    # The last few days (the forecast API can also return past days)
    url = "https://api.open-meteo.com/v1/forecast"
    p = {"latitude": lat, "longitude": lon, "past_days": 10, "forecast_days": 1,
         "daily": VARS, "timezone": "Asia/Kolkata"}
    r = requests.get(url, params=p, timeout=60)
    r.raise_for_status()
    return to_frame(r.json()["daily"])


frames = []
for name, (lat, lon) in MARKETS.items():
    print("fetching", name)
    w = pd.concat([get_archive(lat, lon), get_recent(lat, lon)], ignore_index=True)
    w = w.drop_duplicates("date", keep="last")        # recent data replaces old data
    w = w[w["date"] <= pd.Timestamp(LAST_DAY)]
    w["market"] = name
    frames.append(w)

out = pd.concat(frames, ignore_index=True)
out.to_csv("data/raw/weather.csv", index=False)

print("saved", out.shape)
print("Last weather date per market:")
print(out.groupby("market")["date"].max().to_string())
print("Missing values:")
print(out[["temp", "rain"]].isna().sum().to_string())