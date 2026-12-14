"""Diagrama: cómo divide los datos la validación cruzada."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from comun import AZUL, NARANJA, cargar_limpio, guardar

d, X, y, grupos = cargar_limpio()
est = list(StratifiedKFold(10, shuffle=True, random_state=1).split(X, y))
agr = list(StratifiedGroupKFold(10, shuffle=True, random_state=1).split(X, y, grupos))
leyenda = [Patch(color=AZUL, label="Entrenamiento"), Patch(color=NARANJA, label="Validación")]

fig = plt.figure(figsize=(11, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.35, wspace=0.15)

# A) Las 10 iteraciones
ax = fig.add_subplot(gs[0, :])
for i, (_, te) in enumerate(agr):
    for j in range(10):
        ax.add_patch(Rectangle((j, i), 0.96, 0.8, color=NARANJA if i == j else AZUL))
    ax.text(10.15, i + 0.4, f"{len(te):,} hogares  |  {100*y.iloc[te].mean():.0f}% sin agua",
            va="center", fontsize=9)
ax.set_xlim(0, 13.6)
ax.set_ylim(10, -0.1)
ax.set_xticks(np.arange(10) + 0.48, [f"P{j+1}" for j in range(10)])
ax.set_yticks(np.arange(10) + 0.4, [f"Iteración {i+1}" for i in range(10)])
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
ax.set_title(f"A) Validación cruzada agrupada, k = 10 ({len(y):,} hogares)")
ax.legend(handles=leyenda, frameon=False, ncol=2, loc="upper center",
          bbox_to_anchor=(0.4, -0.07))

# B y C) Iteración 1 en 12 conglomerados reales (2 de validación agrupada)
te_agr = set(grupos.iloc[agr[0][1]])
tam = grupos.value_counts().sort_index()
tam = tam[(tam >= 10) & (tam <= 14)]
val = [g for g in tam.index if g in te_agr][:2]
ent = [g for g in tam.index if g not in te_agr][:10]
muestra = ent[:3] + [val[0]] + ent[3:8] + [val[1]] + ent[8:]
for col, (titulo, corte) in enumerate([("B) Estratificada: mezcla vecinos", est[0]),
                                       ("C) Agrupada: zonas completas", agr[0])]):
    ax = fig.add_subplot(gs[1, col])
    en_val = np.zeros(len(y), bool)
    en_val[corte[1]] = True
    for i, g in enumerate(muestra):
        for j, v in enumerate(en_val[(grupos == g).values]):
            ax.add_patch(Rectangle((j, i), 0.85, 0.8, color=NARANJA if v else AZUL))
    ax.set_xlim(0, 14)
    ax.set_ylim(len(muestra), 0)
    ax.set_xticks([])
    ax.set_yticks(np.arange(len(muestra)) + 0.4,
                  [f"Zona {i+1}" for i in range(len(muestra))] if col == 0 else [""] * len(muestra))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(titulo)
    ax.set_xlabel("Cada cuadro es un hogar (iteración 1)")
guardar("00_esquema_validacion.png")
