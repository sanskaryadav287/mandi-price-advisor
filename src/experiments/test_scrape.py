print("script start")

from agmarknet import Agmarknet

print("library loaded")

api = Agmarknet()

df = api.report(
    start="2026-11-01",
    end="2026-11-20",
    commodity="Tomato",
    state="NCT of Delhi",
    progress=True,
)

print("data aa gaya")
print(df.shape)
print(df.columns.tolist())
print(df.head())