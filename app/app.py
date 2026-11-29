import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import streamlit as st

H = list(range(1, 15))     # forecast horizons: 1 to 14 days
WAIT_RULE = 0.03           # wait only if the model expects at least 3% gain
MAX_AGE_DAYS = 7           # show a warning if the latest data is older than this

st.set_page_config(page_title="Mandi Price Advisor", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("models/bundle_v2.joblib")


@st.cache_data
def load_data():
    data = pd.read_csv("data/processed/features_rel.csv", parse_dates=["date"])
    # Typical percentage error of the model for each horizon (from test results)
    err = pd.read_csv("data/processed/results_v2.csv").set_index("horizon")["MAPE_model"]
    return data, err


bundle = load_model()
models, features = bundle["models"], bundle["features"]
data, mape = load_data()

st.title("Mandi Crop Price Predictor and Best-Selling Window Advisor")
st.caption("Delhi mandis: Azadpur, Shahdara and Keshopur")

# ---------- Sidebar inputs ----------
crop = st.sidebar.selectbox("Crop", sorted(data["commodity"].unique()))
mandis = sorted(data[data["commodity"] == crop]["market"].unique())
market = st.sidebar.selectbox("Mandi", mandis)

g = data[(data["commodity"] == crop) & (data["market"] == market)].sort_values("date")

# Always use the latest available day (the forecast starts from there)
row = g.iloc[[-1]]
now = float(row["modal_price"].iloc[0])
last_date = row["date"].iloc[0]

# ---------- Check how fresh the data is ----------
age = (pd.Timestamp.today().normalize() - last_date).days
st.sidebar.write(f"Latest price date: {last_date:%d %b %Y}")
if age > MAX_AGE_DAYS:
    # Old data: still show the forecast, but warn the user
    st.warning(
        f"Note: the latest data for this mandi is {age} days old ({last_date:%d %b %Y}). "
        "The forecast starts from that date, so please use it only as a demonstration."
    )

# ---------- Forecast for the next 14 days ----------
pred = np.array([now * np.exp(models[h].predict(row[features])[0]) for h in H])
low = pred * (1 - mape.loc[H].values / 100)
high = pred * (1 + mape.loc[H].values / 100)
dates = [last_date + pd.Timedelta(days=h) for h in H]

best = int(pred.argmax())                 # index of the best predicted day
gain = pred[best] / now - 1               # expected gain compared to the latest price

# ---------- Recommendation ----------
if gain >= WAIT_RULE:
    st.success(
        f"WAIT: the best day to sell is {dates[best]:%d %b %Y} ({best + 1} days after the latest price). "
        f"Expected price is about Rs {pred[best]:.0f} per quintal, "
        f"around {gain * 100:.1f}% higher than the latest price."
    )
else:
    st.info("SELL NOW: the model does not expect a gain of 3% or more in the next 14 days.")

c1, c2, c3 = st.columns(3)
c1.metric(f"Latest price, {last_date:%d %b} (Rs/quintal)", f"{now:.0f}")
c2.metric("Best predicted day", f"{dates[best]:%d %b %Y}")
c3.metric("Expected price on that day", f"{pred[best]:.0f}")

# ---------- Chart ----------
hist = g[g["date"] > last_date - pd.Timedelta(days=60)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["date"], y=hist["modal_price"], name="Past price"))
fig.add_trace(go.Scatter(x=dates, y=pred, name="Forecast"))
fig.add_trace(go.Scatter(
    x=dates + dates[::-1], y=list(high) + list(low[::-1]),
    fill="toself", opacity=0.2, line=dict(width=0), name="Likely range"))
fig.add_trace(go.Scatter(x=[dates[best]], y=[pred[best]], mode="markers",
                         marker=dict(size=12, symbol="star"), name="Best day"))
fig.update_layout(xaxis_title="Date", yaxis_title="Modal price (Rs per quintal)")
st.plotly_chart(fig)

# ---------- Notes ----------
with st.expander("How reliable is this?"):
    st.write(
        "Tested on 2023, 2024 and 2025 (model trained only on earlier years). "
        "The model's 'best day' gave an average gain of about 6.5%, compared to about 3.2% "
        "for a random day and 2.8% for always waiting 7 days. "
        "Most of the gain came from tomato. In 2024 it was not better than a random day. "
        "Exact price prediction is hard (the model is only slightly better than a naive baseline), "
        "so it should be used only as an advisory tool."
    )

st.caption("Data: CEDA, Ashoka University, and the Agmarknet portal (Ministry of Agriculture and "
           "Farmers Welfare, Government of India). Weather: Open-Meteo. "
           "Advisory tool only. Prices are not guaranteed.")