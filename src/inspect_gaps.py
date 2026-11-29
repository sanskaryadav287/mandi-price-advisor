import pandas as pd

df = pd.read_csv("data/raw/prices.csv", parse_dates=["date"])
key = ["date", "commodity", "market"]

# 1) Duplicates dekho
dups = df[df.duplicated(key, keep=False)].sort_values(key)
print("Duplicate rows:", len(dups))
print(dups.head(10))
print("\nDuplicates kis mandi/crop me:")
print(dups.groupby(["commodity", "market"]).size())

# 2) Gaps dekho (duplicates ka average lekar, har din ki ek row)
d = df.groupby(key, as_index=False).mean(numeric_only=True)
print("\nGap report:")
for (c, m), g in d.groupby(["commodity", "market"]):
    days = g["date"].sort_values()
    gaps = days.diff().dt.days.dropna()
    full = (days.max() - days.min()).days + 1
    print(f"{c:7} {m:9} din hain: {len(days):4}/{full:4} ({len(days)/full:.0%}) | sabse lamba gap: {int(gaps.max())} din | 7+ din ke gap: {(gaps > 7).sum()}")