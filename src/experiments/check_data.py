import pandas as pd

df = pd.read_csv("data/raw/prices.csv", parse_dates=["date"])

print("Shape:", df.shape)
print("\nMissing values:")
print(df.isna().sum())

print("\nPrice summary:")
print(df[["min_price", "max_price", "modal_price", "arrivals"]].describe().round(1))

print("\nDate range per crop and mandi:")
print(df.groupby(["commodity", "market"])["date"].agg(["min", "max", "count"]))

print("\nDuplicates:", df.duplicated(["date", "commodity", "market"]).sum())

print("\nRows per year:")
print(df.groupby(df["date"].dt.year).size())

print("\nSuspicious prices (<=0 or >10000):")
print(df[(df["modal_price"] <= 0) | (df["modal_price"] > 10000)].head())