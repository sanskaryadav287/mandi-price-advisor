# Mandi Crop Price Predictor and Best-Selling Window Advisor

A machine learning project that forecasts the next 14 days of wholesale prices for tomato, onion and potato in three Delhi mandis (Azadpur, Shahdara and Keshopur), and suggests the best day to sell.

Live app:https://mandi-price-advisor-sanskar.streamlit.app/
## What it does
- Collects daily price and arrival data and weather data
- Trains a LightGBM model on the percentage change in price
- Compares it with simple baselines and XGBoost using a time-based split
- Shows a WAIT or SELL NOW suggestion in a Streamlit app

## Main folders
- app: Streamlit app
- src: data collection, cleaning, training and evaluation scripts
- src/experiments: early tests and debugging scripts
- data/processed: cleaned data and results
- models: saved model
- report_figures: EDA graphs

## Data sources
- Agmarknet data through the CEDA API (CEDA, Ashoka University), 2021 to Oct 2025
- Agmarknet portal reports (Ministry of Agriculture and Farmers Welfare), Nov 2026
- Weather: Open-Meteo

## Limitations
- Data between Nov 2025 and Oct 2026 is not available
- Data is refreshed manually because the Agmarknet portal uses a captcha
- Exact price forecasting is hard: the model is only slightly better than a naive baseline, but it helps to choose a better selling day
- This is an advisory tool only. Prices are not guaranteed.
