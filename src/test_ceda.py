import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("CEDA_API_KEY")
print("key mili:", bool(key))

BASE = "https://api.ceda.ashoka.edu.in/v1/agmarknet"
headers = {"Authorization": f"Bearer {key}"}

r = requests.get(f"{BASE}/commodities", headers=headers, timeout=60)
print("status:", r.status_code)
print(r.text[:600])