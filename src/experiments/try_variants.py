from agmarknet import Agmarknet

api = Agmarknet()

def try_call(label, **kw):
    print("\n=== ", label, kw)
    try:
        df = api.report(**kw)
        print("OK", df.shape)
        print(df.head(3))
    except Exception as e:
        print("FAIL:", type(e).__name__)
        resp = getattr(getattr(e, "__cause__", None), "response", None)
        if resp is not None:
            print("Server said:", resp.text[:500])

try_call("A: purani dates", start="2026-06-01", end="2026-06-05",
         commodity="Tomato", state="NCT of Delhi")

try_call("B: chhoti recent range", start="2026-11-10", end="2026-11-12",
         commodity="Tomato", state="NCT of Delhi")

try_call("C: from_date/to_date naam", from_date="2026-11-10", to_date="2026-11-12",
         commodity="Tomato", state="NCT of Delhi")

try_call("D: state ke bina", start="2026-11-10", end="2026-11-12",
         commodity="Tomato")

try_call("E: sirf price", start="2026-11-10", end="2026-11-12",
         commodity="Tomato", state="NCT of Delhi", data_type="price")