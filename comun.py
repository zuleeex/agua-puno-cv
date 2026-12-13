"""Funciones que usan todos los scripts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")                     # guarda los gráficos como archivos
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).parent
DATOS, FIG, RES = RAIZ / "datos", RAIZ / "figuras", RAIZ / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#898781"
CATEGORICAS = ["HV201", "HV025", "HV024", "HV270"]
NUMERICAS = ["HV040", "HV009"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def cargar_limpio():
    d = pd.read_csv(DATOS / "hogares_limpios.csv",
                    dtype={c: str for c in CATEGORICAS})
    return d, d[CATEGORICAS + NUMERICAS], d["sin_agua"], d["HV001"]


def crear_pipeline(modelo):
    # Todo lo que "aprende" de los datos va dentro del Pipeline (evita fuga)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("num", StandardScaler(), NUMERICAS)])
    return Pipeline([("prep", prep), ("modelo", modelo)])


def guardar(nombre):
    plt.savefig(FIG / nombre)
    plt.close()
    print("Gráfico:", nombre)
