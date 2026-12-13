from pathlib import Path
import pandas as pd

CARPETA = Path(__file__).parent / "datos"

def leer(nombre):
    # sep=None detecta solo si el archivo usa coma o punto y coma
    return pd.read_csv(CARPETA / nombre, sep=None, engine="python",
                       encoding="utf-8-sig", dtype=str)

rech23 = leer("RECH23_2025.csv")   # caracteristicas del hogar
rech0 = leer("RECH0_2025.csv")     # ubicacion y entrevista
print("RECH23:", rech23.shape)
print("RECH0 :", rech0.shape)

# La llave HHID puede traer espacios sobrantes: se quitan antes de unir
for tabla in (rech23, rech0):
    tabla["HHID"] = tabla["HHID"].str.strip()

# validate="1:1" avisa si algun hogar estuviera repetido
datos = rech23.merge(rech0.drop(columns="ID1"), on="HHID",
                     how="inner", validate="1:1")

# Se guardan solo las columnas que usaremos
columnas = ["HHID", "HV001", "HV015", "SH42", "HV201", "HV025",
            "HV024", "HV040", "HV009", "HV270", "HV005"]
datos = datos[columnas]
print("Unidos:", datos.shape)
print("Hogares en Puno:", (datos["HV024"].str.strip() == "21").sum())

datos.to_csv(CARPETA / "hogares_unidos.csv", index=False)
print("Archivo guardado: datos/hogares_unidos.csv")
