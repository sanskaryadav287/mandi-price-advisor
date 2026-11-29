import glob
import os
import re
import shutil
import pandas as pd

RAW = "data/raw"
MANUAL = os.path.join(RAW, "manual")
CEDA_FILE = os.path.join(RAW, "prices_ceda.csv")   # original CEDA data (backup)
OUT_FILE = os.path.join(RAW, "prices.csv")         # final file used by the next steps

# Keep a safe copy of the original CEDA data (only the first time)
if not os.path.exists(CEDA_FILE):
    shutil.copy(OUT_FILE, CEDA_FILE)
    print("Backup created:", CEDA_FILE)

CROPS = {"tomato": "Tomato", "onion": "Onion", "potato": "Potato"}
MARKETS = ["Azadpur", "Shahdara", "Keshopur"]

market_re = re.compile(r"^market name\s*:", re.IGNORECASE)     # "Market Name : APMC Azadpur"
date_re = re.compile(r"^(\d{2}[/-]\d{2}[/-]\d{4})\b(.*)$")     # "02/11/2026 ..."
# Numbers such as 558.20 or 1,000.00 (comma used as thousands separator)
num_re = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

# Read both .csv and .txt files
files = sorted(glob.glob(os.path.join(MANUAL, "*.csv")) + glob.glob(os.path.join(MANUAL, "*.txt")))
print("Files found:", len(files))

rows = []
for f in files:
    name = os.path.basename(f).lower()
    crop = next((v for k, v in CROPS.items() if name.startswith(k)), None)
    if crop is None:
        print("Skipped (file name must start with tomato, onion or potato):", name)
        continue

    market, count = None, 0
    preview = []
    with open(f, encoding="utf-8-sig", errors="ignore") as fh:
        for line in fh:
            # Remove spaces, quotes and commas from the start of the line
            clean = line.strip().lstrip('",\' \t')
            if len(preview) < 4 and clean:
                preview.append(clean[:100])

            # A new market section starts here
            if market_re.match(clean):
                label = clean.split(":", 1)[1]
                market = next((m for m in MARKETS if m.lower() in label.lower()), "other")
                continue

            m = date_re.match(clean)
            if not m or market not in MARKETS:
                continue

            rest = m.group(2)
            if re.search(r"\bNR\b", rest):      # "NR" means Not Reported, so skip this row
                continue

            # Numbers after the date: arrivals, min, max, modal (the variety is text)
            nums = [float(x.replace(",", "")) for x in num_re.findall(rest)]
            if len(nums) == 4:
                arrivals, mn, mx, modal = nums
            elif len(nums) == 3:                # arrivals not reported
                arrivals, (mn, mx, modal) = None, nums
            else:
                continue

            date = pd.to_datetime(m.group(1).replace("-", "/"), dayfirst=True).strftime("%Y-%m-%d")
            rows.append({"date": date, "commodity": crop, "market": market,
                         "min_price": mn, "max_price": mx,
                         "modal_price": modal, "arrivals": arrivals})
            count += 1

    print(f"{name}: {count} rows read")
    if count == 0:
        print("  First lines of this file (to find the problem):")
        for p in preview:
            print("   ", p)

if not rows:
    print("No rows found. Check the files in", MANUAL)
    raise SystemExit

new = pd.DataFrame(rows)
old = pd.read_csv(CEDA_FILE)
combined = pd.concat([old, new], ignore_index=True).drop_duplicates()
combined = combined.sort_values(["commodity", "market", "date"])
combined.to_csv(OUT_FILE, index=False)

print("\nSAVED:", combined.shape)
print("\nLatest date for each crop and market:")
print(combined.groupby(["commodity", "market"])["date"].max().to_string())