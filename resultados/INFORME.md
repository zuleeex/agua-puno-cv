# Análisis complementario

## Tabla 1. Depuración de datos

| Etapa | Hogares | Excluidos |
|---|---|---|
| Hogares unidos | 37331 | 0 |
| Entrevista completa | 33569 | 3762 |
| Con respuesta en SH42 | 29514 | 4055 |

Muestra final usada en el análisis.

## Tabla 2. Variables usadas

| Variable | Rol | Tipo | Descripción |
|---|---|---|---|
| sin_agua (SH42) | Objetivo | Binaria | 1 = no tiene agua todo el día |
| HV201 | Predictora | Categórica | Fuente de agua para beber |
| HV025 | Predictora | Categórica | Urbano o rural |
| HV024 | Predictora | Categórica | Región |
| HV270 | Predictora | Categórica | Índice de riqueza (1 a 5) |
| HV040 | Predictora | Numérica | Altitud (m s. n. m.) |
| HV009 | Predictora | Numérica | Personas en el hogar |
| HV001 | Grupo | Identificador | Conglomerado |

HV001 no es predictora: solo sirve para agrupar.

## Tabla 3. Hogares sin agua todo el día según categoría

| Variable | Categoría | n Perú | % Perú | n Puno | % Puno |
|---|---|---|---|---|---|
| Área | Urbano | 20018 | 44.1 | 360 | 79.8 |
| Área | Rural | 9496 | 30.3 | 386 | 20.5 |
| Riqueza | Más pobre | 8481 | 34.5 | 365 | 24.1 |
| Riqueza | Pobre | 7228 | 54.5 | 172 | 64.4 |
| Riqueza | Medio | 5847 | 53.1 | 134 | 84.3 |
| Riqueza | Rico | 4486 | 39.4 | 59 | 87.1 |
| Riqueza | Más rico | 3472 | 25.7 | 16 | 98.2 |
| Fuente | Red dentro de la vivienda | 21819 | 37.5 | 664 | 54.8 |
| Fuente | Red fuera de la vivienda | 1428 | 44.4 | 75 | 63.3 |
| Fuente | Pilón o grifo público | 475 | 64.3 | 2 | 0.0 |
| Fuente | Agua embotellada | 5750 | 57.1 | 5 | 76.4 |
| Fuente | Otra | 42 | 18.4 | 0 | - |

Porcentajes ponderados. Con n pequeño (menos de 30) la cifra es poco confiable.

## Tabla 4. Estadística descriptiva de las variables numéricas

| Ámbito | Variable | Grupo | n | Media | Mediana | Desv. |
|---|---|---|---|---|---|---|
| Perú | Altitud | Con agua | 16172 | 1666.8 | 1469.0 | 1421.6 |
| Perú | Altitud | Sin agua | 13342 | 1101.3 | 271.0 | 1398.2 |
| Perú | Personas en el hogar | Con agua | 16172 | 3.8 | 4.0 | 1.8 |
| Perú | Personas en el hogar | Sin agua | 13342 | 4.1 | 4.0 | 1.8 |
| Puno | Altitud | Con agua | 389 | 3623.5 | 3883.0 | 906.7 |
| Puno | Altitud | Sin agua | 357 | 3864.3 | 3854.0 | 242.8 |
| Puno | Personas en el hogar | Con agua | 389 | 2.8 | 3.0 | 1.5 |
| Puno | Personas en el hogar | Sin agua | 357 | 3.4 | 3.0 | 1.5 |

Valores de la muestra, sin ponderar.

## Tabla 5. AUC del árbol según su profundidad

| Profundidad | Entrenamiento | Estratificada | Agrupada |
|---|---|---|---|
| 1 | 0.623 | 0.623 | 0.622 |
| 2 | 0.705 | 0.705 | 0.705 |
| 3 | 0.736 | 0.736 | 0.732 |
| 5 | 0.782 | 0.779 | 0.766 |
| 8 | 0.819 | 0.801 | 0.765 |
| 12 | 0.876 | 0.816 | 0.736 |
| 16 | 0.927 | 0.808 | 0.703 |
| 20 | 0.963 | 0.801 | 0.681 |
| 25 | 0.985 | 0.785 | 0.667 |

Si el entrenamiento sube y la validación baja, hay sobreajuste.

## Tabla 6. Efecto del número de pliegues (Random Forest, agrupada)

| k | Datos para entrenar | AUC medio | Desviación |
|---|---|---|---|
| 3 | 67% | 0.788 | 0.012 |
| 5 | 80% | 0.788 | 0.015 |
| 10 | 90% | 0.79 | 0.016 |

Random Forest con mínimo 20 hogares por hoja.

## Tabla 7. Matriz de confusión según el umbral

| Ámbito | Umbral | VP | FN | FP | VN | Sensibilidad | Especificidad | Precisión |
|---|---|---|---|---|---|---|---|---|
| Perú | 0.3 | 11212 | 2130 | 7792 | 8380 | 0.84 | 0.518 | 0.59 |
| Perú | 0.4 | 9447 | 3895 | 4096 | 12076 | 0.708 | 0.747 | 0.698 |
| Perú | 0.5 | 8233 | 5109 | 2604 | 13568 | 0.617 | 0.839 | 0.76 |
| Perú | 0.6 | 6993 | 6349 | 1565 | 14607 | 0.524 | 0.903 | 0.817 |
| Puno | 0.3 | 281 | 76 | 98 | 291 | 0.787 | 0.748 | 0.741 |
| Puno | 0.4 | 279 | 78 | 81 | 308 | 0.782 | 0.792 | 0.775 |
| Puno | 0.5 | 279 | 78 | 81 | 308 | 0.782 | 0.792 | 0.775 |
| Puno | 0.6 | 278 | 79 | 75 | 314 | 0.779 | 0.807 | 0.788 |

VP: sin agua bien detectados. FN: sin agua que el modelo no detecta.

## Tabla 8. Desempeño del modelo por región

| Región | Hogares | % sin agua | AUC |
|---|---|---|---|
| Ica | 1132 | 85.7 | 0.469 |
| Tumbes | 904 | 92.3 | 0.479 |
| Huancavelica | 1226 | 27.1 | 0.482 |
| Apurímac | 1147 | 37.0 | 0.551 |
| Tacna | 1030 | 54.3 | 0.58 |
| Lambayeque | 1091 | 69.9 | 0.591 |
| Madre de Dios | 1040 | 25.9 | 0.599 |
| Huánuco | 1167 | 31.4 | 0.614 |
| Cajamarca | 1108 | 32.8 | 0.623 |
| Lima | 3812 | 20.7 | 0.624 |
| Ayacucho | 1347 | 27.2 | 0.628 |
| Loreto | 676 | 71.8 | 0.639 |
| Callao | 1113 | 29.6 | 0.644 |
| Ucayali | 1030 | 79.1 | 0.65 |
| Arequipa | 1073 | 18.8 | 0.683 |
| Moquegua | 1145 | 35.9 | 0.69 |
| Junín | 1109 | 53.5 | 0.691 |
| Áncash | 1064 | 45.1 | 0.701 |
| Cusco | 1125 | 39.2 | 0.736 |
| Piura | 1027 | 84.7 | 0.752 |
| Amazonas | 1243 | 33.4 | 0.761 |
| San Martín | 1113 | 57.9 | 0.779 |
| Puno | 746 | 55.8 | 0.78 |
| La Libertad | 1123 | 78.9 | 0.789 |
| Pasco | 923 | 36.2 | 0.806 |

El modelo predice conglomerados no vistos, pero sí conoce otros de la misma región.

# Gráficos

## Cómo se dividen los datos

![Cómo se dividen los datos](../figuras/00_esquema_validacion.png)

La agrupada manda zonas completas a validación; la estratificada mezcla vecinos.

## Puno frente al Perú

![Puno frente al Perú](../figuras/01_puno_vs_peru.png)

Porcentajes ponderados, por área.

## Comparación entre regiones

![Comparación entre regiones](../figuras/02_regiones.png)

Puno se compara con el promedio nacional.

## Falta de agua según riqueza

![Falta de agua según riqueza](../figuras/03_riqueza.png)

Es una asociación, no una causa. En Puno los niveles altos tienen pocos hogares.

## Holdout repetido

![Holdout repetido](../figuras/04_holdout.png)

Cada punto es una partición 70/30 distinta.

## AUC en cada pliegue

![AUC en cada pliegue](../figuras/05_auc_pliegues.png)

La línea es el promedio de 10 pliegues.

## Curvas ROC

![Curvas ROC](../figuras/06_roc.png)

Cuanto más arriba a la izquierda, mejor.

## Matriz de confusión

![Matriz de confusión](../figuras/07_confusion.png)

Random Forest con validación agrupada.

## Importancia de variables

![Importancia de variables](../figuras/08_importancia.png)

Cuánto baja el AUC al desordenar cada variable.

## Subajuste y sobreajuste

![Subajuste y sobreajuste](../figuras/09_sobreajuste.png)

Si el entrenamiento sube y la validación baja, el modelo está memorizando.

## Desempeño por región

![Desempeño por región](../figuras/10_auc_regiones.png)

Un AUC de 0,5 equivale a adivinar.
