"""Análisis complementario: tablas explicativas, sobreajuste, k, umbral y regiones."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from comun import (AZUL, NARANJA, GRIS, DATOS, RES, cargar_limpio,
                   crear_pipeline, guardar)

d, X, y, grupos = cargar_limpio()
puno = d[d["HV024"] == "21"]
informe = ["# Análisis complementario\n"]


def agregar(titulo, tabla, nota, archivo):
    """Guarda la tabla en CSV y la añade al informe."""
    tabla.to_csv(RES / archivo, index=False, encoding="utf-8-sig")
    print(f"\n{titulo}\n{tabla.to_string(index=False)}")
    filas = ["| " + " | ".join(map(str, tabla.columns)) + " |",
             "|" + "---|" * len(tabla.columns)]
    filas += ["| " + " | ".join(map(str, f)) + " |" for f in tabla.astype(str).values]
    informe.append(f"## {titulo}\n\n" + "\n".join(filas) + f"\n\n{nota}\n")


def pct(t):
    return round(100 * np.average(t["sin_agua"], weights=t["peso"]), 1) if len(t) else "-"


# TABLA 1. Depuración de datos
u = pd.read_csv(DATOS / "hogares_unidos.csv", dtype=str).apply(lambda s: s.str.strip())
n = [len(u), (u.HV015 == "1").sum(), len(d)]
agregar("Tabla 1. Depuración de datos", pd.DataFrame({
    "Etapa": ["Hogares unidos", "Entrevista completa", "Con respuesta en SH42"],
    "Hogares": n, "Excluidos": [0, n[0] - n[1], n[1] - n[2]]}),
    "Muestra final usada en el análisis.", "tabla1_depuracion.csv")

# TABLA 2. Variables
agregar("Tabla 2. Variables usadas", pd.DataFrame(
    [["sin_agua (SH42)", "Objetivo", "Binaria", "1 = no tiene agua todo el día"],
     ["HV201", "Predictora", "Categórica", "Fuente de agua para beber"],
     ["HV025", "Predictora", "Categórica", "Urbano o rural"],
     ["HV024", "Predictora", "Categórica", "Región"],
     ["HV270", "Predictora", "Categórica", "Índice de riqueza (1 a 5)"],
     ["HV040", "Predictora", "Numérica", "Altitud (m s. n. m.)"],
     ["HV009", "Predictora", "Numérica", "Personas en el hogar"],
     ["HV001", "Grupo", "Identificador", "Conglomerado"]],
    columns=["Variable", "Rol", "Tipo", "Descripción"]),
    "HV001 no es predictora: solo sirve para agrupar.", "tabla2_variables.csv")

# TABLA 3. Porcentaje sin agua por categoría
etiquetas = {
    "HV025": ("Área", {"1": "Urbano", "2": "Rural"}),
    "HV270": ("Riqueza", {"1": "Más pobre", "2": "Pobre", "3": "Medio",
                          "4": "Rico", "5": "Más rico"}),
    "HV201": ("Fuente", {"11": "Red dentro de la vivienda", "12": "Red fuera de la vivienda",
                         "13": "Pilón o grifo público", "71": "Agua embotellada", "96": "Otra"})}
filas = []
for col, (nombre, niveles) in etiquetas.items():
    for cod, texto in niveles.items():
        a, b = d[d[col] == cod], puno[puno[col] == cod]
        filas.append([nombre, texto, len(a), pct(a), len(b), pct(b)])
agregar("Tabla 3. Hogares sin agua todo el día según categoría", pd.DataFrame(
    filas, columns=["Variable", "Categoría", "n Perú", "% Perú", "n Puno", "% Puno"]),
    "Porcentajes ponderados. Con n pequeño (menos de 30) la cifra es poco confiable.",
    "tabla3_categorias.csv")

# TABLA 4. Variables numéricas según la clase
filas = []
for amb, t in [("Perú", d), ("Puno", puno)]:
    for col, nombre in [("HV040", "Altitud"), ("HV009", "Personas en el hogar")]:
        for clase, texto in [(0, "Con agua"), (1, "Sin agua")]:
            v = t.loc[t.sin_agua == clase, col]
            filas.append([amb, nombre, texto, len(v), round(v.mean(), 1),
                          round(v.median(), 1), round(v.std(), 1)])
agregar("Tabla 4. Estadística descriptiva de las variables numéricas", pd.DataFrame(
    filas, columns=["Ámbito", "Variable", "Grupo", "n", "Media", "Mediana", "Desv."]),
    "Valores de la muestra, sin ponderar.", "tabla4_numericas.csv")

# GRÁFICO 9 y TABLA 5. Subajuste y sobreajuste, según la profundidad del árbol
profundidades = [1, 2, 3, 5, 8, 12, 16, 20, 25]
divisores = {"Estratificada": list(StratifiedKFold(10, shuffle=True, random_state=1).split(X, y)),
             "Agrupada": list(StratifiedGroupKFold(10, shuffle=True, random_state=1).split(X, y, grupos))}
filas = []
for p in profundidades:
    fila = [p]
    for esquema, cortes in divisores.items():
        ent, val = [], []
        for tr, te in cortes:
            m = crear_pipeline(DecisionTreeClassifier(max_depth=p, random_state=1))
            m.fit(X.iloc[tr], y.iloc[tr])
            ent.append(roc_auc_score(y.iloc[tr], m.predict_proba(X.iloc[tr])[:, 1]))
            val.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        if esquema == "Estratificada":
            fila.append(round(np.mean(ent), 3))
        fila.append(round(np.mean(val), 3))
    filas.append(fila)
t5 = pd.DataFrame(filas, columns=["Profundidad", "Entrenamiento", "Estratificada", "Agrupada"])
agregar("Tabla 5. AUC del árbol según su profundidad", t5,
        "Si el entrenamiento sube y la validación baja, hay sobreajuste.",
        "tabla5_sobreajuste.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
for col, color in [("Entrenamiento", GRIS), ("Estratificada", AZUL), ("Agrupada", NARANJA)]:
    ax.plot(t5.Profundidad, t5[col], marker="o", color=color, label=col)
ax.set_xlabel("Profundidad máxima del árbol (complejidad)")
ax.set_ylabel("AUC")
ax.set_title("Subajuste y sobreajuste")
ax.legend(frameon=False)
guardar("09_sobreajuste.png")


def bosque():
    return crear_pipeline(RandomForestClassifier(100, min_samples_leaf=20,
                                                 random_state=1, n_jobs=-1))


def fuera_de_pliegue(k):
    prob, aucs = np.zeros(len(y)), []
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=1).split(X, y, grupos):
        prob[te] = bosque().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], prob[te]))
    return prob, aucs


# TABLA 6. Efecto de k
filas = []
for k in [3, 5, 10]:
    prob_k, a = fuera_de_pliegue(k)
    filas.append([k, f"{100*(k-1)/k:.0f}%", round(np.mean(a), 3), round(np.std(a, ddof=1), 3)])
    if k == 10:
        prob = prob_k
agregar("Tabla 6. Efecto del número de pliegues (Random Forest, agrupada)", pd.DataFrame(
    filas, columns=["k", "Datos para entrenar", "AUC medio", "Desviación"]),
    "Random Forest con mínimo 20 hogares por hoja.", "tabla6_k.csv")

# TABLA 7. Umbral de decisión
es_puno = (d.HV024 == "21").values
filas = []
for amb, m in [("Perú", np.ones(len(y), bool)), ("Puno", es_puno)]:
    for umbral in [0.3, 0.4, 0.5, 0.6]:
        vn, fp, fn, vp = confusion_matrix(y[m], (prob[m] >= umbral).astype(int)).ravel()
        filas.append([amb, umbral, vp, fn, fp, vn, round(vp / (vp + fn), 3),
                      round(vn / (vn + fp), 3), round(vp / (vp + fp), 3)])
agregar("Tabla 7. Matriz de confusión según el umbral", pd.DataFrame(filas, columns=[
    "Ámbito", "Umbral", "VP", "FN", "FP", "VN", "Sensibilidad", "Especificidad", "Precisión"]),
    "VP: sin agua bien detectados. FN: sin agua que el modelo no detecta.",
    "tabla7_umbral.csv")

# TABLA 8 y GRÁFICO 10. Desempeño por región
nombres = ("Amazonas Áncash Apurímac Arequipa Ayacucho Cajamarca Callao Cusco "
           "Huancavelica Huánuco Ica Junín La_Libertad Lambayeque Lima Loreto "
           "Madre_de_Dios Moquegua Pasco Piura Puno San_Martín Tacna Tumbes Ucayali").split()
filas = []
for cod in d.HV024.unique():
    m = (d.HV024 == cod).values
    filas.append([nombres[int(cod) - 1].replace("_", " "), int(m.sum()),
                  pct(d[m]), round(roc_auc_score(y[m], prob[m]), 3)])
t8 = pd.DataFrame(filas, columns=["Región", "Hogares", "% sin agua", "AUC"]).sort_values("AUC")
agregar("Tabla 8. Desempeño del modelo por región", t8,
        "El modelo predice conglomerados no vistos, pero sí conoce otros de la misma región.",
        "tabla8_regiones.csv")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(t8["Región"], t8["AUC"], color=[NARANJA if r == "Puno" else GRIS for r in t8["Región"]])
ax.axvline(0.5, color="black", lw=1, ls=":")
ax.set_xlabel("AUC (0,5 = azar)")
ax.set_title("¿En qué regiones predice mejor?")
guardar("10_auc_regiones.png")

# Gráficos del análisis, con su explicación, al final del informe
figuras = [
    ("00_esquema_validacion", "Cómo se dividen los datos",
     "La agrupada manda zonas completas a validación; la estratificada mezcla vecinos."),
    ("01_puno_vs_peru", "Puno frente al Perú", "Porcentajes ponderados, por área."),
    ("02_regiones", "Comparación entre regiones", "Puno se compara con el promedio nacional."),
    ("03_riqueza", "Falta de agua según riqueza",
     "Es una asociación, no una causa. En Puno los niveles altos tienen pocos hogares."),
    ("04_holdout", "Holdout repetido", "Cada punto es una partición 70/30 distinta."),
    ("05_auc_pliegues", "AUC en cada pliegue", "La línea es el promedio de 10 pliegues."),
    ("06_roc", "Curvas ROC", "Cuanto más arriba a la izquierda, mejor."),
    ("07_confusion", "Matriz de confusión", "Random Forest con validación agrupada."),
    ("08_importancia", "Importancia de variables",
     "Cuánto baja el AUC al desordenar cada variable."),
    ("09_sobreajuste", "Subajuste y sobreajuste",
     "Si el entrenamiento sube y la validación baja, el modelo está memorizando."),
    ("10_auc_regiones", "Desempeño por región", "Un AUC de 0,5 equivale a adivinar.")]
informe.append("# Gráficos\n")
for archivo, titulo, nota in figuras:
    informe.append(f"## {titulo}\n\n![{titulo}](../figuras/{archivo}.png)\n\n{nota}\n")

(RES / "INFORME.md").write_text("\n".join(informe), encoding="utf-8")
print("\nInforme guardado en resultados/INFORME.md")
