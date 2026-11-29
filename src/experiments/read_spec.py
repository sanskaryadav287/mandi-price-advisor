import os
import json
import requests

ROOT = "https://api.ceda.ashoka.edu.in"
text = requests.get(ROOT + "/documentation/swagger-ui-init.js", timeout=30).text

# "paths" wala hissa dhoondo
i = text.index('"paths"')
start = text.index("{", i)
depth, in_str, esc = 0, False, False
end = len(text)
for j in range(start, len(text)):
    ch = text[j]
    if in_str:
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            in_str = False
    else:
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = j + 1
                break

paths = json.loads(text[start:end])

os.makedirs("data/raw", exist_ok=True)
with open("data/raw/ceda_spec.json", "w") as f:
    json.dump(paths, f, indent=2)

def short(s):
    if not isinstance(s, dict):
        return "?"
    t = s.get("type")
    if t == "object":
        return "{" + ", ".join(f"{k}:{short(v)}" for k, v in s.get("properties", {}).items()) + "}"
    if t == "array":
        return "[" + short(s.get("items", {})) + "]"
    return str(t)

for p, methods in paths.items():
    for m, d in methods.items():
        print("\n=====", m.upper(), p)
        print(d.get("summary", ""))
        rb = d.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
        for k, v in rb.get("properties", {}).items():
            print("  INPUT:", k, "|", v.get("type"), "|", v.get("enum", ""), "|", v.get("description", "")[:120])
        for code, r in d.get("responses", {}).items():
            sch = r.get("content", {}).get("application/json", {}).get("schema")
            print("  RESP", code, "-", r.get("description", "")[:60], short(sch) if sch else "")