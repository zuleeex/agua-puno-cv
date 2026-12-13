"""Holdout: por qué una sola partición no basta."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from comun import AZUL, cargar_limpio, crear_pipeline, guardar

d, X, y, grupos = cargar_limpio()
modelos = {"Base (sin modelo)": DummyClassifier(strategy="prior"),
           "Regresión logística": LogisticRegression(max_iter=2000),
           "Árbol de decisión": DecisionTreeClassifier(max_depth=8, random_state=1),
           "Random Forest": RandomForestClassifier(150, min_samples_leaf=5,
                                                   random_state=1, n_jobs=-1)}
res = {n: [] for n in modelos}
for semilla in range(20):                       # 20 particiones 70/30 distintas
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y,
                                      random_state=semilla)
    for nombre, m in modelos.items():
        p = crear_pipeline(m).fit(Xa, ya).predict_proba(Xb)[:, 1]
        res[nombre].append(roc_auc_score(yb, p))
for n, v in res.items():
    print(f"{n:22s} AUC mín {min(v):.3f}  máx {max(v):.3f}  media {np.mean(v):.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
nombres = list(res)[1:]
for i, n in enumerate(nombres):
    ax.scatter(res[n], np.full(20, i), color=AZUL, alpha=0.6, s=40)
ax.set_yticks(range(len(nombres)), nombres)
ax.invert_yaxis()
ax.set_xlabel("AUC en la partición de prueba")
ax.set_title("Holdout: cada punto es una partición 70/30 distinta")
guardar("04_holdout.png")
