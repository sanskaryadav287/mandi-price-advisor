import os
import json
import time
import requests
import pandas as pd
from dotenv import load_dotenv

# ---------- SETTINGS ----------
START, END = "2021-01-01", "2026-11-27"
CROPS = {"Tomato": 78, "Onion": 23, "Potato": 24}      # CEDA commodity IDs
STATE_ID = 7                                             # NCT of Delhi
MARKETS = {4747: ("Azadpur", 91), 446: ("Shahdara", 92), 445: ("Keshopur", 96)}
PAUSE = 3                                                # har request ke baad rukne ka time (sec)

load_dotenv()
KEY = os.getenv("CEDA_API_KEY")
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
BASE = "https://api.ceda.ashoka.edu.in/v1/agmarknet"
os.makedirs("data/raw/parts", exist_ok=True)


def post(endpoint, body):
    """Request bhejta hai. 429 aaye to ruk kar dobara try karta hai."""
    for attempt in range(1, 16):
        r = requests.post(f"{BASE}/{endpoint}", headers=HEADERS, json=body, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            ra = r.headers.get("Retry-After", "")
            wait = int(ra) if ra.isdigit() else 60
            if attempt == 1:
                print("  429 headers:", {k: v for k, v in r.headers.items()
                                         if "limit" in k.lower() or "retry" in k.lower()})
            print(f"  rate limit, {wait} sec ruk raha hu (try {attempt}/15)")
            time.sleep(wait)
            continue
        print("  ERROR", r.status_code, r.text[:300])
        return None
    return None


def rows(resp):
    if not resp:
        return []
    if "output" in resp:
        resp = resp["output"]
    return resp.get("data", []) or []


def year_chunks(start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while s <= e:
        ce = min(pd.Timestamp(year=s.year, month=12, day=31), e)
        out.append((s.strftime("%Y-%m-%d"), ce.strftime("%Y-%m-%d")))
        s = ce + pd.Timedelta(days=1)
    return out


district_ids = sorted({d for _, d in MARKETS.values()})
market_ids = list(MARKETS.keys())

all_price, all_qty = [], []
for crop, cid in CROPS.items():
    for a, b in year_chunks(START, END):
        for endpoint, bucket in [("prices", all_price), ("quantities", all_qty)]:
            f = f"data/raw/parts/{endpoint}_{cid}_{a[:4]}.json"
            if os.path.exists(f):
                data = json.load(open(f))
            else:
                body = {"commodity_id": cid, "state_id": STATE_ID,
                        "district_id": district_ids, "market_id": market_ids,
                        "from_date": a, "to_date": b}
                resp = post(endpoint, body)
                if resp is None:
                    print("  SKIP:", crop, a[:4], endpoint)
                    continue
                data = rows(resp)
                json.dump(data, open(f, "w"))
                time.sleep(PAUSE)
            bucket += data
            print(f"{crop} {a[:4]} {endpoint}: {len(data)} rows")

prices = pd.DataFrame(all_price).drop_duplicates()
if prices.empty:
    print("Koi price data nahi aaya.")
    raise SystemExit

qty = pd.DataFrame(all_qty).drop_duplicates()
prices["date"] = prices["date"].str[:10]
if not qty.empty:
    qty["date"] = qty["date"].str[:10]
    qty = qty.drop_duplicates(subset=["date", "commodity_id", "market_id"])
    prices = prices.merge(qty[["date", "commodity_id", "market_id", "quantity"]],
                          on=["date", "commodity_id", "market_id"], how="left")
else:
    prices["quantity"] = None

prices["market"] = prices["market_id"].map({k: v[0] for k, v in MARKETS.items()})
prices["commodity"] = prices["commodity_id"].map({v: k for k, v in CROPS.items()})
prices = prices.rename(columns={"quantity": "arrivals"})

final = prices[["date", "commodity", "market", "min_price", "max_price",
                "modal_price", "arrivals"]].sort_values(["commodity", "market", "date"])
final.to_csv("data/raw/prices.csv", index=False)

print("\nSAVED:", final.shape)
print("Date range:", final["date"].min(), "->", final["date"].max())
print(final.groupby(["commodity", "market"]).size())