"""Validación cruzada estratificada vs agrupada, con validación anidada."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from comun import AZUL, NARANJA, RES, cargar_limpio, crear_pipeline, guardar

d, X, y, grupos = cargar_limpio()
es_puno = (d["HV024"] == "21").values
modelos = {
    "Regresión logística": (LogisticRegression(max_iter=2000), {"modelo__C": [0.1, 1, 10]}),
    "Árbol de decisión": (DecisionTreeClassifier(random_state=1),
                          {"modelo__max_depth": [3, 5, 8, 12]}),
    "Random Forest": (RandomForestClassifier(100, random_state=1, n_jobs=-1),
                      {"modelo__min_samples_leaf": [5, 20, 50]})}
esquemas = {"Estratificada": StratifiedKFold, "Agrupada": StratifiedGroupKFold}

tabla, por_pliegue, prob, elegidos, importancias = [], {}, {}, [], []
for esquema, Clase in esquemas.items():
    externo = Clase(n_splits=10, shuffle=True, random_state=1)
    g = grupos if esquema == "Agrupada" else None
    particiones = list(externo.split(X, y, g))
    # % de hogares de prueba cuyo conglomerado también está en el entrenamiento
    vecinos = np.mean([grupos.iloc[te].isin(grupos.iloc[tr]).mean() for tr, te in particiones])
    print(f"{esquema}: {100*vecinos:.1f}% de la prueba tiene vecinos en el entrenamiento")
    for nombre, (modelo, rejilla) in modelos.items():
        p, filas = np.zeros(len(y)), []
        for tr, te in particiones:                      # ciclo EXTERNO: evalúa
            interno = Clase(n_splits=3, shuffle=True, random_state=2)
            gi = None if g is None else g.iloc[tr]
            cortes = list(interno.split(X.iloc[tr], y.iloc[tr], gi))
            busq = GridSearchCV(crear_pipeline(modelo), rejilla, cv=cortes,
                                scoring="roc_auc")      # ciclo INTERNO: elige
            busq.fit(X.iloc[tr], y.iloc[tr])
            p[te] = busq.predict_proba(X.iloc[te])[:, 1]
            pred = (p[te] >= 0.5).astype(int)
            filas.append([roc_auc_score(y.iloc[te], p[te]),
                          balanced_accuracy_score(y.iloc[te], pred),
                          recall_score(y.iloc[te], pred),
                          precision_score(y.iloc[te], pred)])
            elegidos.append([esquema, nombre, str(busq.best_params_)])
            if esquema == "Agrupada" and nombre == "Random Forest":
                imp = permutation_importance(busq.best_estimator_, X.iloc[te], y.iloc[te],
                                             scoring="roc_auc", n_repeats=5, random_state=1)
                importancias.append(imp.importances_mean)
        f = np.array(filas)
        por_pliegue[esquema, nombre], prob[esquema, nombre] = f[:, 0], p
        fila = {"Validación": esquema, "Modelo": nombre}
        for j, m in enumerate(["AUC", "Exactitud balanceada", "Sensibilidad", "Precisión"]):
            fila[m], fila[m + " (desv.)"] = f[:, j].mean(), f[:, j].std(ddof=1)
        fila["AUC Puno"] = roc_auc_score(y[es_puno], p[es_puno])
        tabla.append(fila)

t = pd.DataFrame(tabla)
print(t.round(3).to_string(index=False))
t.round(4).to_csv(RES / "comparacion.csv", index=False)
e = pd.DataFrame(elegidos, columns=["Validación", "Modelo", "Parámetro"])
print(e.value_counts().sort_index().to_string())

# Gráfico: AUC en cada pliegue
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for k, (esq, color) in enumerate([("Estratificada", AZUL), ("Agrupada", NARANJA)]):
    for i, nombre in enumerate(modelos):
        v = por_pliegue[esq, nombre]
        xx = i - 0.18 + 0.36 * k
        ax.scatter(np.full(10, xx), v, color=color, alpha=0.5, s=28, label=esq if i == 0 else None)
        ax.hlines(v.mean(), xx - 0.13, xx + 0.13, color=color, lw=3)
        ax.annotate(f"{v.mean():.3f}", (xx, v.max() + 0.006), ha="center", fontsize=9)
ax.set_xticks(range(3), list(modelos))
ax.set_ylabel("AUC")
ax.set_title("AUC en los 10 pliegues (la línea es el promedio)")
ax.legend(frameon=False, loc="upper left")
guardar("05_auc_pliegues.png")

# Gráfico: curvas ROC del Random Forest (predicciones fuera de pliegue)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (titulo, m) in zip(axs, [("Perú", np.ones(len(y), bool)), ("Puno", es_puno)]):
    for esq, color in [("Estratificada", AZUL), ("Agrupada", NARANJA)]:
        fpr, tpr, _ = roc_curve(y[m], prob[esq, "Random Forest"][m])
        auc = roc_auc_score(y[m], prob[esq, "Random Forest"][m])
        ax.plot(fpr, tpr, color=color, label=f"{esq} (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_title(f"Curva ROC: {titulo}")
    ax.set_xlabel("Falsos positivos")
    ax.set_ylabel("Verdaderos positivos")
    ax.legend(loc="lower right")
guardar("06_roc.png")

# Gráfico: matrices de confusión (Random Forest, validación agrupada)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (titulo, m) in zip(axs, [("Perú", np.ones(len(y), bool)), ("Puno", es_puno)]):
    ConfusionMatrixDisplay.from_predictions(
        y[m], (prob["Agrupada", "Random Forest"][m] >= 0.5).astype(int), ax=ax,
        display_labels=["Con agua", "Sin agua"], cmap="Blues", colorbar=False)
    ax.set_title(titulo)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
fig.tight_layout(w_pad=5)
guardar("07_confusion.png")

# Gráfico: importancia de variables
nombres = {"HV201": "Fuente de agua", "HV025": "Urbano / rural", "HV024": "Región",
           "HV270": "Riqueza", "HV040": "Altitud", "HV009": "Personas en el hogar"}
imp = pd.Series(np.mean(importancias, axis=0), index=[nombres[c] for c in X.columns]).sort_values()
print(imp.round(3).to_string())
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imp.index, imp.values, color=AZUL)
ax.set_xlabel("Cuánto baja el AUC al desordenar la variable")
ax.set_title("¿Qué variables pesan más? (Random Forest)")
guardar("08_importancia.png")
