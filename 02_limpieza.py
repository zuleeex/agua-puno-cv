import pandas as pd
from comun import DATOS

d = pd.read_csv(DATOS / "hogares_unidos.csv", dtype=str)
d = d.apply(lambda s: s.str.strip())
pasos = [("Hogares unidos", len(d))]

d = d[d["HV015"] == "1"]                  # solo entrevistas completas
pasos.append(("Entrevista completa", len(d)))

d = d[d["SH42"].isin(["0", "1"])].copy()  # solo hogares con respuesta
pasos.append(("Con respuesta en SH42", len(d)))

for c in ["HV001", "HV009", "HV040", "HV005"]:
    d[c] = pd.to_numeric(d[c])
d["sin_agua"] = (d["SH42"] == "0").astype(int)   # 1 = NO tiene agua todo el día
d["peso"] = d["HV005"] / 1_000_000               # factor de ponderación DHS

for nombre, n in pasos:
    print(f"{nombre:25s} {n:6d}")
print("Valores faltantes:", int(d.isna().sum().sum()))
print("Fuentes de agua con respuesta:", sorted(d["HV201"].unique()))
d.to_csv(DATOS / "hogares_limpios.csv", index=False)
