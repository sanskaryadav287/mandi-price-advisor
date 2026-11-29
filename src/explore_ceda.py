import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("CEDA_API_KEY")
headers = {"Authorization": f"Bearer {key}"}
ROOT = "https://api.ceda.ashoka.edu.in"
BASE = ROOT + "/v1/agmarknet"

# 1) Tomato, Onion, Potato ke ID
r = requests.get(f"{BASE}/commodities", headers=headers, timeout=60)
items = r.json()["output"]["data"]
print("--- COMMODITY IDs ---")
for it in items:
    if any(n in it["commodity_name"] for n in ["Tomato", "Onion", "Potato"]):
        print(it)

# 2) API ka documentation (spec) dhoondo
print("\n--- API SPEC ---")
for path in ["/documentation/json", "/openapi.json", "/swagger.json"]:
    try:
        s = requests.get(ROOT + path, headers=headers, timeout=30)
        print(path, s.status_code)
        if s.status_code == 200:
            spec = s.json()
            for p, methods in spec.get("paths", {}).items():
                for m, d in methods.items():
                    params = [(x.get("name"), x.get("required")) for x in d.get("parameters", [])]
                    body = d.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
                    print(m.upper(), p, params, list(body.get("properties", {}).keys()))
            break
    except Exception as e:
        print(path, "error:", type(e).__name__)

# 3) Baaki endpoints ko bina parameter ke chhoona, error me hint milta hai
print("\n--- PROBE ---")
for ep in ["geographies", "markets", "prices"]:
    s = requests.get(f"{BASE}/{ep}", headers=headers, timeout=60)
    print(ep, s.status_code, s.text[:300])