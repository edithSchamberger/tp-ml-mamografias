# Clasificación de lesiones mamográficas: fine-tuning de una ResNet frente a baselines lineales con PCA

TP Final de Machine Learning, Maestría en Tecnología de la Información, Universidad de Palermo
(Prof. Marcelo Bozunovsky). Danisa Fernández, Horacio Patricelli y Edith Schamberger.

El paper está en [`paper/Paper_TP_ML_final_v2.pdf`](paper/Paper_TP_ML_final_v2.pdf).

## Objetivo

Clasificar recortes de lesiones de CBIS-DDSM en **benigna / maligna** y medir cuánto aporta el
fine-tuning de una red preentrenada frente a un clasificador lineal. Se comparan, con la misma partición
y el mismo protocolo, tres modelos:

1. **ResNet-34** preentrenada en ImageNet, con el último bloque residual y una capa final nueva entrenables.
2. **PCA sobre píxeles** (imágenes de 64×64, 95 % de varianza) + regresión logística con pesos de clase.
3. **PCA sobre las 512 características** de la ResNet-34 congelada + regresión logística (*linear probing*).

Protocolo: partición 70/15/15 **por paciente** (código `P_xxxxx`), estratificada y fija (semilla 42);
cinco semillas para la ResNet; época, `C` y umbral elegidos solo en validación; test usado una vez por
modelo y semilla; AUC con IC 95 % por bootstrap de pacientes y test de DeLong; estudio complementario
con dos bloques descongelados.

Resultados publicados (AUC en test): ResNet 0,771 ± 0,005 · PCA sobre características 0,747 · PCA sobre
píxeles 0,652. Están en [`results/colab_original/`](results/colab_original/).

## Notebooks

- **Principal:** [`notebooks/colab_reproduccion.ipynb`](notebooks/colab_reproduccion.ipynb). Corre el
  código de `src/` en Colab: verificación de datos, prueba rápida y reproducción completa. Es el punto de
  partida para volver a correr el trabajo.
- **Original:** [`notebooks/original/TP_ML_mamografias.ipynb`](notebooks/original/TP_ML_mamografias.ipynb).
  Es el notebook ejecutado en Colab con sus salidas: **contiene los resultados que reporta el paper** y se
  conserva sin cambios como registro de esa corrida. El paper lo cita por su nombre
  (`TP_ML_mamografias.ipynb`).

## Estructura

```
notebooks/
  colab_reproduccion.ipynb     notebook principal: corre el código de src/ en Colab
  original/
    TP_ML_mamografias.ipynb    notebook ejecutado con los resultados del paper (sin cambios)
src/
  config.py                    hiperparámetros (Tabla 2 del paper)
  download_data.py             descarga de CBIS-DDSM desde Kaggle
  data.py                      lectura de CSV, rutas de los recortes, partición por paciente
  baselines.py                 PCA + regresión logística (píxeles y características)
  resnet.py                    entrenamiento de la ResNet-34
  metrics.py                   umbrales, bootstrap por paciente, DeLong
  figures.py                   figuras 1–3 y grilla de control
  check_data.py                verificación de los datos
  run_all.py                   todo el pipeline con un comando
scripts/
  extract_notebook_results.py  extrae tablas, figuras y log de la corrida original
  make_fake_dataset.py         dataset sintético para probar el código sin Kaggle
results/
  colab_original/              resultados del paper (extraídos del notebook)
  reproduccion/                se crea al correr run_all
paper/                         PDF final
```

Correspondencia con el notebook original: celda 6 → `data.load_cases`; 10–11 → `data.patient_split`;
13 → `data.preload_images`; 15 → `metrics`; 17 y 22 → `baselines`; 20 → `resnet`; 24–26 → `run_all`;
28 → `figures`.

## Instalación

Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Con GPU NVIDIA, instalá antes `torch` y `torchvision` con CUDA siguiendo https://pytorch.org.
Sin GPU el código corre, pero la corrida completa tarda muchas horas: usá Colab (ver más abajo).

## Datos

Se usa la copia en JPEG de CBIS-DDSM publicada en Kaggle:
[`awsaf49/cbis-ddsm-breast-cancer-image-dataset`](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset).
**Los datos no están en el repositorio** (ocupan varios GB y se distribuyen con su propia licencia).

1. Creá un token en Kaggle (*Settings → API → Create New Token*) y guardá `kaggle.json` en
   `~/.kaggle/` (en Windows, `C:\Users\<usuario>\.kaggle\`), o definí `KAGGLE_USERNAME` y `KAGGLE_KEY`.
   Nunca lo subas al repositorio (`.gitignore` ya lo excluye).
2. Descargá:
   ```bash
   python -m src.download_data
   ```
   Imprime la ruta de los datos y la recuerda para los otros comandos. Para usar una carpeta ya
   descargada, pasá `--data-root RUTA` a `check_data` o `run_all`.

Licencia y atribución: CBIS-DDSM se distribuye bajo **CC BY 3.0**. Citar:

- R. S. Lee et al., "A curated mammography data set for use in computer-aided detection and diagnosis
  research", *Scientific Data* 4, 170177 (2017).
- R. Sawyer Lee, F. Gimenez, A. Hoogi y D. Rubin, "Curated Breast Imaging Subset of DDSM" [Dataset],
  The Cancer Imaging Archive (2016). DOI: 10.7937/K9/TCIA.2016.7O02S9CY.

## Cómo correr

```bash
# 1. Verificar los datos: grilla de 16 recortes por clase, control de máscaras, partición sin fugas
python -m src.check_data

# 2. Prueba rápida (1 semilla, 2 épocas, sin estudio de 2 bloques): confirma que todo corre
python -m src.run_all --quick

# 3. Reproducción completa del paper (5 semillas + estudio de 2 bloques)
python -m src.run_all --seeds 5
```

Opciones de `run_all`: `--data-root`, `--out`, `--epochs`, `--no-ablation`, `--num-workers`, `--device`.

### En Google Colab (recomendado si no hay GPU)

Abrí [`notebooks/colab_reproduccion.ipynb`](notebooks/colab_reproduccion.ipynb) en Colab, elegí GPU T4,
completá `REPO_URL` (o subí un `.zip` del repo) y ejecutá todo. Tarda unos 35–40 min y al final
descarga `resultados_reproduccion.zip`. El notebook original
[`notebooks/original/TP_ML_mamografias.ipynb`](notebooks/original/TP_ML_mamografias.ipynb) también corre
en Colab de punta a punta.

### Probar sin descargar los datos

```bash
python scripts/make_fake_dataset.py /tmp/cbis_falso
python -m src.run_all --quick --data-root /tmp/cbis_falso --out results/prueba_fake
```

Las imágenes son sintéticas: solo sirve para comprobar que el código no falla.

## Dónde quedan los resultados

- `results/verificacion_datos/`: grilla de control, `verificacion.json`, `sospechosas_mascara.csv`.
- `results/reproduccion/` (o `results/quick/` con `--quick`): `tabla1_dataset.csv`,
  `tabla3_resultados.csv`, `tabla4_auc_por_semilla.csv`, `tabla5_bloques.csv`, `delong.csv`,
  `resultados_detalle.csv`, figuras `fig1`–`fig3`, `datos_para_el_paper.json` (mismos nombres que el
  notebook), y además `historial_entrenamiento.csv`, `epocas_elegidas.csv`, `predicciones.csv`,
  `dif_auc_bootstrap.csv` (IC por paciente de la diferencia de AUC) y `comparacion_con_paper.csv`.

Detalle en [`results/README.md`](results/README.md).

## Reproducibilidad

- La partición (semilla 42) y los dos baselines son deterministas.
- La ResNet usa semillas fijas, pero el entrenamiento en GPU con precisión mixta no es determinista
  bit a bit: una nueva corrida puede dar AUC levemente distintos de los del paper.
  `comparacion_con_paper.csv` muestra las diferencias; los números del paper no se ajustan.
- Los pesos entrenados no se guardan en el repositorio.
