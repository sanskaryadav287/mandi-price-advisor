from agmarknet import Agmarknet

api = Agmarknet()
f = api.filters()

states = f.states
print("STATES columns:", states.columns.tolist())
mask = states.astype(str).apply(lambda r: r.str.contains("Delhi", case=False).any(), axis=1)
print(states[mask])

print()
com = f.commodities
print("COMMODITY columns:", com.columns.tolist())
mask = com.astype(str).apply(lambda r: r.str.contains("Tomato|Onion|Potato", case=False).any(), axis=1)
print(com[mask])