import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("CEDA_API_KEY")
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
ROOT = "https://api.ceda.ashoka.edu.in"
BASE = ROOT + "/v1/agmarknet"

# 1) Delhi ki state aur district ID
g = requests.get(f"{BASE}/geographies", headers=headers, timeout=60).json()["output"]["data"]
print("--- DELHI ---")
for row in g:
    if "Delhi" in row["census_state_name"]:
        print(row)

# 2) API ka manual dhoondo
print("\n--- SPEC ---")
cands = [
    "/documentation/swagger-ui-init.js",
    "/documentation/swagger.json",
    "/documentation/openapi.json",
    "/api-docs",
    "/swagger.json",
]
for path in cands:
    try:
        s = requests.get(ROOT + path, timeout=30)
        print(path, s.status_code, len(s.text))
        if s.status_code == 200 and '"paths"' in s.text:
            i = s.text.index('"paths"')
            print(s.text[i:i + 5000])
            break
    except Exception as e:
        print(path, "error:", type(e).__name__)

# 3) markets aur prices ko POST se try karo (khali body)
print("\n--- POST PROBE ---")
for ep in ["markets", "prices"]:
    s = requests.post(f"{BASE}/{ep}", headers=headers, json={}, timeout=60)
    print(ep, s.status_code, s.text[:400])