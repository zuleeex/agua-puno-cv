# Hogares sin agua todo el día en Puno y el Perú

Predicción de hogares sin agua para beber todo el día (`SH42 == 0`) y comparación de esquemas de validación cruzada con datos de la **ENDES 2025 (INEI)**.

**Autora:** Zulema Yasmile Luque Cornejo
**Curso:** Ciencia de Datos 2026-II, Universidad Nacional del Altiplano (UNA Puno)

**🌐 [Ver el informe web](https://zuleeex.github.io/agua-puno-cv/)**  
**📊 [Ver las tablas y gráficos en el repositorio](resultados/INFORME.md)**

---

## 1. Problema y pregunta
La falta de agua durante todo el día afecta la higiene, la salud y la organización de los hogares.

¿La validación cruzada estratificada y la agrupada por conglomerado estiman el mismo desempeño?

## 2. Datos
ENDES 2025, módulos `RECH0` y `RECH23`, unidos por `HHID`. Los diccionarios están en `datos/`.

| Etapa | Hogares |
|---|---|
| Hogares unidos | 37 331 |
| Con entrevista completa | 33 569 |
| Con respuesta en `SH42` (analizados) | 29 514 |

## 3. Método
- **Objetivo:** `sin_agua` (1 = no tiene agua todo el día).
- **Predictoras:** fuente de agua (`HV201`), área (`HV025`), región (`HV024`), riqueza (`HV270`), altitud (`HV040`) y personas en el hogar (`HV009`).
- **Modelos:** regresión logística, árbol de decisión y Random Forest.
- **Holdout** 70/30 repetido 20 veces.
- **Validación cruzada anidada** (10 pliegues externos, 3 internos), estratificada y agrupada por conglomerado (`HV001`).
- **Sin fuga de información:** la codificación y el escalado se ajustan dentro de cada pliegue con un `Pipeline`.

![Esquema de la validación cruzada](figuras/00_esquema_validacion.png)

## 4. Resultados (AUC)

| Modelo | Estratificada | Agrupada | Puno (agrupada) |
|---|---|---|---|
| Regresión logística | 0,768 | 0,765 | 0,745 |
| Árbol de decisión | 0,816 | 0,765 | 0,783 |
| Random Forest | 0,834 | 0,790 | 0,780 |

![AUC por pliegue](figuras/05_auc_pliegues.png)

## 5. Interpretación
- Con ponderación, el 56 % de los hogares analizados de Puno no tiene agua todo el día, frente al 41 % nacional. En Puno es 80 % en zona urbana y 21 % en zona rural.
- La validación estratificada es optimista: el 99,8 % de los hogares de prueba tiene vecinos de su conglomerado en el entrenamiento.
- Para predecir en zonas no vistas, la estimación adecuada es la agrupada.
- Las variables que más pesan son la región, la altitud y el área urbana o rural.
- Un buen promedio nacional no garantiza el mismo desempeño en todas las regiones.

## 6. Limitaciones
- Solo incluye hogares a los que se preguntó `SH42` (red pública, agua embotellada u otra fuente); no abarca río, pozo ni camión cisterna.
- Los porcentajes descriptivos ponderados usan `HV005`; los modelos no usan ponderación.
- La importancia de variables indica asociación, no causa.

## 7. Cómo reproducirlo
Requiere Python 3.12 y Git.

```
git clone https://github.com/zuleeex/agua-puno-cv.git
cd agua-puno-cv
py -m pip install -r requirements.txt
py 01_carga_union.py
py 02_limpieza.py
py 03_exploracion.py
py 04_modelos.py
py 05_validacion.py
py 06_esquema_pliegues.py
py 07_tablas.py
py 08_informe_web.py
```

El script `05` tarda varios minutos. Los resultados pueden variar ligeramente con otras versiones de las librerías.

| Carpeta o archivo | Contenido |
|---|---|
| `datos/` | Datos originales, procesados y diccionarios |
| `figuras/` | Gráficos |
| `resultados/` | Tablas en CSV e informe |
| `comun.py` | Funciones compartidas |
| `docs/` | Informe web |
