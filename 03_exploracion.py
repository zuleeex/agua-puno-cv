import matplotlib.pyplot as plt
import numpy as np
from comun import AZUL, NARANJA, GRIS, cargar_limpio, guardar

d, *_ = cargar_limpio()
puno = d[d["HV024"] == "21"]

def pct(t):  # porcentaje PONDERADO de hogares sin agua todo el día
    return 100 * np.average(t["sin_agua"], weights=t["peso"])

# 1. Puno frente al Perú
etiquetas = ["Total", "Urbano", "Rural"]
filtros = [None, "1", "2"]
peru_v = [pct(d if f is None else d[d.HV025 == f]) for f in filtros]
puno_v = [pct(puno if f is None else puno[puno.HV025 == f]) for f in filtros]
x = np.arange(3)
fig, ax = plt.subplots(figsize=(8, 4.5))
for dx, v, color, nom in [(-0.2, peru_v, AZUL, "Perú"), (0.2, puno_v, NARANJA, "Puno")]:
    ax.bar_label(ax.bar(x + dx, v, 0.38, color=color, label=nom), fmt="%.0f%%")
    print(nom, dict(zip(etiquetas, np.round(v, 1))))
ax.set_xticks(x, etiquetas)
ax.set_ylabel("% de hogares (ponderado)")
ax.set_title("Hogares sin agua para beber todo el día, ENDES 2025")
ax.set_ylim(0, 100)
ax.legend(frameon=False)
guardar("01_puno_vs_peru.png")

# 2. Por región
regiones = ("Amazonas Áncash Apurímac Arequipa Ayacucho Cajamarca Callao Cusco "
            "Huancavelica Huánuco Ica Junín La_Libertad Lambayeque Lima Loreto "
            "Madre_de_Dios Moquegua Pasco Piura Puno San_Martín Tacna Tumbes Ucayali").split()
v = {regiones[int(k) - 1].replace("_", " "): pct(t) for k, t in d.groupby("HV024")}
v = dict(sorted(v.items(), key=lambda p: p[1]))
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(list(v), list(v.values()), color=[NARANJA if k == "Puno" else GRIS for k in v])
ax.axvline(pct(d), color=AZUL, ls="--", label=f"Perú: {pct(d):.0f}%")
ax.set_xlabel("% de hogares sin agua todo el día (ponderado)")
ax.set_title("Puno comparado con las demás regiones")
ax.legend(frameon=False, loc="lower right")
guardar("02_regiones.png")

# 3. Índice de riqueza
niveles = ["Más pobre", "Pobre", "Medio", "Rico", "Más rico"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for datos, color, nom in [(d, AZUL, "Perú"), (puno, NARANJA, "Puno")]:
    ax.plot(niveles, [pct(datos[datos.HV270 == str(i)]) for i in range(1, 6)],
            marker="o", lw=2, color=color, label=nom)
ax.set_ylim(0, 100)
ax.set_ylabel("% sin agua todo el día (ponderado)")
ax.set_title("Falta de agua según nivel de riqueza")
ax.legend(frameon=False)
guardar("03_riqueza.png")
