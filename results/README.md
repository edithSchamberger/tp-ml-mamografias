# Resultados

## `colab_original/` — la corrida que reporta el paper

Extraído de las salidas de `notebooks/original/TP_ML_mamografias.ipynb` (Colab, GPU Tesla T4) con
`python scripts/extract_notebook_results.py`. No se recalculó ni se cambió ningún número.

| Archivo | Contenido | Tabla/figura del paper |
|---|---|---|
| `tabla1_dataset.csv` | pacientes, imágenes y % de malignas por partición | Tabla 1 |
| `tabla3_resultados.csv` | AUC, IC 95 %, sensibilidad y especificidad en test | Tabla 3 |
| `tabla4_auc_por_semilla.csv` | AUC en test por semilla (S1–S5 = semillas 0–4) | Tabla 4 |
| `tabla5_bloques.csv` | 1 vs. 2 bloques descongelados | Tabla 5 |
| `delong.csv` | test de DeLong, ResNet vs. cada baseline, por semilla | Sección 5 |
| `datos_para_el_paper.json` | k y C de los baselines, hardware, tamaño del dataset | Sección 4.4 |
| `fig1_curvas_aprendizaje.png`, `fig2_roc.png`, `fig3_matriz_confusion.png` | figuras (a la resolución de pantalla del notebook) | Figuras 1–3 |
| `control_visual_12_recortes.png` | control visual de que se usan recortes y no máscaras | — |
| `log_entrenamiento.csv` | pérdida de entrenamiento y validación y AUC de validación por época, semilla y cantidad de bloques (del log impreso, 3 decimales) | Figura 1 |
| `epocas_elegidas.csv` | época con mayor AUC de validación por semilla | Sección 5 |
| `curvas_promedio_1bloque.csv` | media y desvío por época entre semillas | Figura 1 |

Lo que la corrida original **no** guardó: `resultados_detalle.csv` (umbrales y sensibilidad a 90 % por
semilla), el AUC de entrenamiento por época y las predicciones por imagen. Por eso el IC bootstrap de la
diferencia de AUC necesita volver a correr el modelo.

## `reproduccion/` — corrida con `python -m src.run_all --seeds 5`

Se crea al correr el pipeline. Usa los mismos nombres de archivo que el notebook y agrega
`historial_entrenamiento.csv`, `epocas_elegidas.csv`, `predicciones.csv`, `dif_auc_bootstrap.csv` y
`comparacion_con_paper.csv`. Si se vuelve a correr, los números de la ResNet pueden diferir levemente
de los de `colab_original/` (el entrenamiento en GPU no es determinista bit a bit).

`quick/` y `prueba*/` son corridas de prueba y Git las ignora.
