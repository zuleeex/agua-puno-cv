# Hogares sin agua todo el día en Puno y el Perú

Predicción de la falta de disponibilidad continua de agua para beber (`SH42 == 0`) y comparación de esquemas de validación cruzada con datos de la **ENDES 2025 (INEI)**.

**Autora:** Zulema Yasmile Luque Cornejo  
**Curso:** Ciencia de Datos 2026-II — Universidad Nacional del Altiplano (UNA Puno)  

---

## 1. Problema y contexto local
En el Perú y particularmente en **Puno**, la falta de disponibilidad de agua para consumo durante todo el día impacta la higiene doméstica, la salud pública y la organización cotidiana de los hogares.

A partir de los hogares con entrevista completa (`HV015 == 1`) y respuesta válida en `SH42` de la ENDES 2025:
* **Nivel nacional:** `13,342` de `29,514` hogares (`45.21%`) reportan no tener agua disponible todo el día, distribuidos en `3,147` conglomerados (`HV001`).
* **Región Puno:** `357` de `746` hogares (`47.86%`) en `90` conglomerados reportan no tener agua todo el día, con un marcado contraste entre el área urbana (`77.50%`, `n = 360`) y la rural (`20.21%`, `n = 386`).

---

## 2. Objetivo y pregunta de investigación
* **Objetivo:** Construir modelos supervisados para predecir qué hogares no cuentan con agua disponible todo el día (`SH42 == 0`), comparando esquemas de validación cruzada, evaluando la estabilidad entre *folds* y evitando fuga de información (*data leakage*).
* **Pregunta guía:** ¿La validación cruzada estratificada (`StratifiedKFold`) y la validación cruzada estratificada y agrupada por conglomerado (`StratifiedGroupKFold` por `HV001`) producen estimaciones similares de desempeño y dispersión entre *folds*, o la agrupación por conglomerado revela una brecha de generalización en hogares de zonas no vistas?

---

## 3. Datos
* **Fuente:** Encuesta Demográfica y de Salud Familiar (**ENDES 2025**), Instituto Nacional de Estadística e Informática (INEI).
* **Archivos utilizados:**
  * `RECH0_2025.csv`: características básicas del hogar, conglomerado (`HV001`), entrevista completa (`HV015`), departamento (`HV024`) y área urbano/rural (`HV025`).
  * `RECH23_2025.csv`: características de vivienda, fuentes/tratamiento de agua (`HV201`, `HV204`, `HV237`, `HV237A`, `SH42`, `SH48`, `SH50`, etc.).
* **Precaución metodológica:** Se excluyen variables identificadoras irrelevantes, campos vacíos y cualquier variable que filtre directamente la respuesta, realizando imputación/codificación dentro de cada *fold*.

---