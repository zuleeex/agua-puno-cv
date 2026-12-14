"""Genera la página web del informe (docs/index.html) a partir de los resultados."""
import shutil
import numpy as np
import pandas as pd
from comun import RAIZ, RES, FIG, cargar_limpio

DOCS = RAIZ / "docs"
(DOCS / "figuras").mkdir(parents=True, exist_ok=True)
for f in FIG.glob("*.png"):
    shutil.copy(f, DOCS / "figuras" / f.name)
(DOCS / ".nojekyll").write_text("")

d, *_ = cargar_limpio()
puno = d[d.HV024 == "21"]
leer = lambda n: pd.read_csv(RES / n, encoding="utf-8-sig")
comp = pd.read_csv(RES / "comparacion.csv")
t = {i: leer(n) for i, n in enumerate(
    ["tabla1_depuracion.csv", "tabla2_variables.csv", "tabla3_categorias.csv",
     "tabla4_numericas.csv", "tabla5_sobreajuste.csv", "tabla6_k.csv",
     "tabla7_umbral.csv", "tabla8_regiones.csv"], start=1)}


def num(x, dec=3):
    return f"{x:.{dec}f}".replace(".", ",")


def pct(x):
    return 100 * np.average(x.sin_agua, weights=x.peso)


def auc(esquema, modelo, col="AUC"):
    return comp[(comp["Validación"] == esquema) & (comp["Modelo"] == modelo)][col].iloc[0]


def tabla(df):
    return '<div class="scroll">' + df.to_html(index=False, border=0, na_rep="-") + "</div>"


def figura(nombre, titulo, se_ve, significa):
    return (f'<figure><img src="figuras/{nombre}.png" alt="{titulo}">'
            f"<figcaption><b>{titulo}.</b></figcaption></figure>"
            f"<p><b>Qué se ve:</b> {se_ve}</p><p><b>Qué significa:</b> {significa}</p>")


rf_e, rf_a = auc("Estratificada", "Random Forest"), auc("Agrupada", "Random Forest")
pu_e, pu_a = (auc("Estratificada", "Random Forest", "AUC Puno"),
              auc("Agrupada", "Random Forest", "AUC Puno"))
s = t[5]
mejor = s.loc[s["Agrupada"].idxmax()]
ultimo = s.iloc[-1]
u = t[7][t[7]["Umbral"] == 0.5].set_index("Ámbito")
reg = t[8].sort_values("AUC")
k = t[6]
nom = lambda c: c.replace("_", " ")

resumen = comp[["Validación", "Modelo", "AUC", "AUC (desv.)", "Exactitud balanceada",
                "Sensibilidad", "Precisión", "AUC Puno"]].round(3)

secciones = [
("problema", "1. Problema", f"""
<p>No tener agua durante todo el día afecta la higiene, la salud y la organización del hogar.
Este trabajo predice qué hogares no tienen agua para beber todo el día y responde:</p>
<blockquote>¿La validación cruzada estratificada y la agrupada por conglomerado estiman el mismo desempeño?</blockquote>
<p>El análisis usa todo el Perú y toma a <b>Puno</b> como caso de interés.</p>"""),

("datos", "2. Datos", f"""
<p>Encuesta Demográfica y de Salud Familiar (ENDES) 2025 del INEI, módulos RECH0 y RECH23,
unidos por el identificador del hogar.</p>{tabla(t[1])}
<p>La muestra final tiene <b>{len(d):,} hogares</b> en {d.HV001.nunique():,} conglomerados.
La pregunta solo se hizo a algunos tipos de fuente (red pública, agua embotellada u otra),
así que las conclusiones no abarcan río, pozo ni camión cisterna.</p>
<h3>Variables</h3>{tabla(t[2])}"""),

("exploracion", "3. Análisis exploratorio",
 figura("01_puno_vs_peru", "Puno frente al Perú",
        f"En Puno el {pct(puno):.0f} % no tiene agua todo el día, frente al {pct(d):.0f} % nacional. "
        f"En zona urbana de Puno es {pct(puno[puno.HV025=='1']):.0f} % y en zona rural {pct(puno[puno.HV025=='2']):.0f} %.",
        "En Puno el problema se concentra en las ciudades. Los porcentajes usan el factor de ponderación.")
 + figura("02_regiones", "Comparación entre regiones",
          "Las barras ordenan las regiones; Puno está resaltado y la línea marca el promedio nacional.",
          "La falta de agua cambia mucho según la región, por eso la región ayuda a predecir.")
 + figura("03_riqueza", "Falta de agua según riqueza",
          "En el Perú es mayor en los niveles pobre y medio. En Puno sube con el nivel de riqueza.",
          "Es una asociación, no una causa: en Puno los niveles altos son urbanos y tienen pocos hogares.")
 + "<h3>Por categoría</h3>" + tabla(t[3])
 + "<p>Las cifras con menos de 30 hogares son poco confiables.</p>"
 + "<h3>Variables numéricas</h3>" + tabla(t[4])
 + "<p>Se comparan hogares con y sin agua. En el Perú, los hogares sin agua están en zonas de menor altitud "
   "(mediana mucho más baja); el número de personas casi no cambia.</p>"),

("metodo", "4. Método", f"""
<table><tr><th>Etapa</th><th>Qué se hizo</th><th>Script</th></tr>
<tr><td>Carga y unión</td><td>Unir RECH0 y RECH23</td><td>01</td></tr>
<tr><td>Limpieza</td><td>Entrevistas completas y respuesta válida</td><td>02</td></tr>
<tr><td>Exploración</td><td>Porcentajes ponderados y gráficos</td><td>03</td></tr>
<tr><td>Holdout</td><td>20 particiones 70/30</td><td>04</td></tr>
<tr><td>Validación cruzada</td><td>Anidada, estratificada y agrupada</td><td>05 y 06</td></tr>
<tr><td>Análisis complementario</td><td>Sobreajuste, k, umbral y regiones</td><td>07</td></tr></table>
<p><b>Modelos:</b> regresión logística, árbol de decisión y Random Forest.</p>
<p><b>Validación cruzada de k pliegues:</b> los datos se dividen en k partes; se entrena con k−1 y se
valida con la restante, repitiendo k veces.</p>
<p><b>Estratificada:</b> conserva la proporción de clases. <b>Agrupada:</b> además deja cada conglomerado
completo en un solo pliegue. <b>Anidada:</b> un ciclo interno elige los parámetros y uno externo evalúa.</p>
<p><b>Fuga de información:</b> la codificación y el escalado van dentro de un Pipeline.</p>"""
 + figura("00_esquema_validacion", "Cómo se dividen los datos",
          "La estratificada reparte hogares de una misma zona entre entrenamiento y validación; la agrupada envía zonas completas.",
          "Solo la agrupada prueba el modelo en lugares que nunca vio.")),

("holdout", "5. Holdout: una sola partición",
 figura("04_holdout", "Holdout repetido",
        "Cada punto es el AUC de una partición distinta.",
        "El resultado depende del azar del corte. La variación es pequeña porque la muestra es grande, "
        "pero el holdout aleatorio también mezcla vecinos.")),

("resultados", "6. Resultados de la validación cruzada", tabla(resumen)
 + figura("05_auc_pliegues", "AUC en cada pliegue",
          f"Random Forest pasa de {num(rf_e)} (estratificada) a {num(rf_a)} (agrupada).",
          "La estratificada es optimista. Para zonas nuevas, la estimación adecuada es la agrupada.")
 + figura("06_roc", "Curvas ROC",
          f"En Puno el AUC baja de {num(pu_e)} a {num(pu_a)}.",
          "La curva más cercana a la esquina superior izquierda separa mejor las dos clases.")
 + figura("07_confusion", "Matriz de confusión",
          "Aciertos en la diagonal y errores fuera de ella (Random Forest, validación agrupada).",
          "Sirve para ver cuántos hogares sin agua quedan sin detectar.")
 + figura("08_importancia", "Importancia de variables",
          "Región, altitud y área urbana o rural son las que más pesan.",
          "Al desordenarlas el modelo empeora más. Indica asociación, no causa.")),

("sobreajuste", "7. Subajuste y sobreajuste", tabla(s)
 + figura("09_sobreajuste", "AUC según la profundidad del árbol",
          f"La validación agrupada es máxima con profundidad {int(mejor.Profundidad)} ({num(mejor.Agrupada)}). "
          f"Con profundidad {int(ultimo.Profundidad)} el entrenamiento llega a {num(ultimo.Entrenamiento)} "
          f"y la agrupada cae a {num(ultimo.Agrupada)}.",
          "Un árbol muy simple no aprende (subajuste) y uno muy profundo memoriza (sobreajuste). "
          "La validación estratificada disimula parte del problema.")),

("k", "8. ¿Cuántos pliegues usar?", tabla(k) + f"""
<p><b>Qué significa:</b> el AUC medio va de {num(k['AUC medio'].min())} a {num(k['AUC medio'].max())}.
En estos datos importa más <i>cómo</i> se divide que el valor de k.</p>"""),

("umbral", "9. Umbral de decisión", tabla(t[7]) + f"""
<p><b>Qué se ve:</b> con umbral 0,5 se detecta el {100*u.loc['Perú','Sensibilidad']:.0f} % de los hogares sin agua
del Perú y el {100*u.loc['Puno','Sensibilidad']:.0f} % de Puno.</p>
<p><b>Qué significa:</b> bajar el umbral detecta más hogares sin agua, pero aumenta las falsas alarmas.
Esta tabla usa un Random Forest con mínimo 20 hogares por hoja, por lo que puede diferir un poco del gráfico anterior.</p>"""),

("regiones", "10. Desempeño por región", tabla(t[8])
 + figura("10_auc_regiones", "AUC por región",
          f"El mejor valor está en {nom(reg.iloc[-1]['Región'])} ({num(reg.iloc[-1]['AUC'])}) y el peor en "
          f"{nom(reg.iloc[0]['Región'])} ({num(reg.iloc[0]['AUC'])}).",
          "Un buen promedio nacional no garantiza el mismo desempeño en todas las regiones. "
          "Un AUC de 0,5 o menos equivale a no distinguir mejor que el azar.")),

("conclusiones", "11. Conclusiones", f"""
<ol><li>La forma de dividir los datos cambia la conclusión: {num(rf_e)} frente a {num(rf_a)} en Random Forest.</li>
<li>Con datos agrupados por zonas, la validación cruzada debe respetar esos grupos.</li>
<li>Más complejidad no es mejor: el árbol profundo memoriza.</li>
<li>En Puno, la falta de agua todo el día es sobre todo urbana.</li></ol>
<h3>Limitaciones</h3>
<ul><li>Solo incluye hogares a los que se hizo la pregunta SH42.</li>
<li>Los modelos no usan ponderación.</li>
<li>Se analiza un solo año; no se puede hablar de cambios en el tiempo.</li>
<li>Puno tiene {len(puno)} hogares en la muestra analizada.</li></ul>"""),

("reproducir", "12. Cómo reproducirlo", """
<pre>git clone https://github.com/zuleeex/agua-puno-cv.git
cd agua-puno-cv
py -m pip install -r requirements.txt
py 01_carga_union.py
py 02_limpieza.py
py 03_exploracion.py
py 04_modelos.py
py 05_validacion.py
py 06_esquema_pliegues.py
py 07_tablas.py
py 08_informe_web.py</pre>"""),

("referencias", "Referencias", """
<ul><li>Torres Cruz, F. (2026). <i>Validación cruzada</i> (guía del curso). FINESI, UNA Puno.</li>
<li>Instituto Nacional de Estadística e Informática. ENDES 2025.</li>
<li>Breiman, L. (2001). Random forests. <i>Machine Learning, 45</i>, 5–32.</li>
<li>Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. <i>JMLR, 12</i>, 2825–2830.</li>
<li>Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical,
or phylogenetic structure. <i>Ecography, 40</i>, 913–929.</li></ul>""")]

CSS = """body{margin:0;background:#fcfcfb;color:#1f1f1e;font:16px/1.65 system-ui,sans-serif}
header,main,nav{max-width:860px;margin:auto;padding:0 18px}header{padding-top:36px}
h1{line-height:1.2}h2{margin-top:48px;border-bottom:3px solid #eb6834;padding-bottom:6px}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:14px}a{color:#1c5cab}
img{max-width:100%;height:auto;border:1px solid #e4e3df;border-radius:6px;background:#fff}
figure{margin:24px 0 8px}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;margin:14px 0}
th,td{border-bottom:1px solid #e4e3df;padding:6px 10px;text-align:left}th{background:#f1f0ec}
blockquote,.resumen{border-left:4px solid #2a78d6;margin:16px 0;padding:8px 16px;background:#eef4fc}
pre{background:#f1f0ec;padding:14px;overflow-x:auto;border-radius:6px}footer{text-align:center;margin:40px;font-size:13px}"""

menu = "".join(f'<a href="#{i}">{titulo}</a>' for i, titulo, _ in secciones)
cuerpo = "".join(f'<section id="{i}"><h2>{titulo}</h2>{html}</section>' for i, titulo, html in secciones)
pagina = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Puno sin agua: validación cruzada</title><style>{CSS}</style></head><body>
<header><h1>Puno sin agua las 24 horas: predicción con validación cruzada (ENDES 2025)</h1>
<p>Zulema Yasmile Luque Cornejo · Ingeniería Estadística e Informática · UNA Puno · Ciencia de Datos 2026-II</p>
<div class="resumen"><b>Resumen.</b> Con {len(d):,} hogares de la ENDES 2025 se predijo la falta de agua para beber
durante todo el día. La validación estratificada dio un AUC de {num(rf_e)} con Random Forest y la agrupada
por conglomerado {num(rf_a)}; la diferencia muestra que mezclar vecinos produce una estimación optimista.</div>
<p><a href="https://github.com/zuleeex/agua-puno-cv">Ver código y datos en GitHub</a></p></header>
<nav>{menu}</nav><main>{cuerpo}</main>
<footer>UNA Puno · FINESI · 2026</footer></body></html>"""
(DOCS / "index.html").write_text(pagina, encoding="utf-8")
print("Página creada: docs/index.html")
