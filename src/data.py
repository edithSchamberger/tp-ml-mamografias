"""Preparación de datos y partición por paciente (notebook, celdas 6, 10, 11 y 13).

- Se unen los cuatro CSV oficiales (masas y calcificaciones, train y test).
- Etiqueta: 1 si la patología es MALIGNANT; 0 si es BENIGN o BENIGN_WITHOUT_CALLBACK.
- La ruta del recorte se toma de dicom_info.csv (SeriesDescription == "cropped images"). En la copia
  de Kaggle, a veces el recorte figura en la columna de la máscara: se prueban ambas columnas.
- Partición 70/15/15 por paciente (código P_xxxxx), estratificada según si la paciente tiene alguna
  lesión maligna, con semilla fija.
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

CASE_CSVS = [("mass_case_description_train_set.csv", "masa"),
             ("mass_case_description_test_set.csv", "masa"),
             ("calc_case_description_train_set.csv", "calcificación"),
             ("calc_case_description_test_set.csv", "calcificación")]
SPLITS = ["train", "val", "test"]


def find_file(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    assert hits, f"No encontré {name} dentro de {root}"
    return hits[0]


def load_cases(data_root):
    """Devuelve (df, cases): df con una fila por recorte usado; cases con todas las lesiones."""
    csv_dir = Path(find_file(data_root, "mass_case_description_train_set.csv")).parent
    jpeg_hits = glob.glob(os.path.join(data_root, "**", "jpeg"), recursive=True)
    assert jpeg_hits, f"No encontré la carpeta jpeg dentro de {data_root}"
    jpeg_dir = Path(jpeg_hits[0])

    frames = []
    for f, tipo in CASE_CSVS:
        d = pd.read_csv(csv_dir / f)
        d["tipo"] = tipo
        frames.append(d)
    cases = pd.concat(frames, ignore_index=True)

    # dicom_info dice qué serie es "cropped images", cuál "ROI mask images", etc.
    info = pd.read_csv(csv_dir / "dicom_info.csv")
    info = info[info["SeriesDescription"].astype(str).str.strip() == "cropped images"]

    def to_local(p):
        p = str(p)
        i = p.find("jpeg/")
        return str(jpeg_dir / p[i + 5:]) if i >= 0 else None

    uid2crop = {u: to_local(p) for u, p in zip(info["SeriesInstanceUID"], info["image_path"])}

    def crop_path(row):
        # En el CSV, a veces el recorte figura en la columna de la máscara: se prueban ambas.
        for col in ["cropped image file path", "ROI mask file path"]:
            uid = str(row[col]).strip().split("/")[-2]
            if uid in uid2crop and os.path.exists(uid2crop[uid]):
                return uid2crop[uid]
        return None

    def crop_source(row):
        # Solo para diagnóstico: de qué columna salió el recorte.
        for col in ["cropped image file path", "ROI mask file path"]:
            uid = str(row[col]).strip().split("/")[-2]
            if uid in uid2crop and os.path.exists(uid2crop[uid]):
                return col
        return None

    cases["path"] = cases.apply(crop_path, axis=1)
    cases["path_from"] = cases.apply(crop_source, axis=1)
    cases["label"] = cases["pathology"].astype(str).str.upper().str.startswith("MALIGNANT").astype(int)
    cases["patient"] = cases["patient_id"].astype(str).str.strip()
    df = cases.dropna(subset=["path"]).drop_duplicates("path").reset_index(drop=True)
    return df, cases


def summary(df, cases):
    return {"lesiones": int(len(cases)), "sin_recorte": int(cases["path"].isna().sum()),
            "imagenes_usadas": int(len(df)), "pacientes": int(df["patient"].nunique()),
            "pct_malignas": round(float(100 * df["label"].mean()), 1),
            "recortes_tomados_de_columna_mascara": int((df["path_from"] == "ROI mask file path").sum())}


def patient_split(df, seed=42, val=0.15, test=0.15):
    pat = df.groupby("patient")["label"].max()     # paciente maligna si tiene alguna lesión maligna
    p_trval, p_test = train_test_split(pat.index, test_size=test, stratify=pat.values, random_state=seed)
    p_train, p_val = train_test_split(p_trval, test_size=val / (1 - test),
                                      stratify=pat.loc[p_trval].values, random_state=seed)
    split = pd.Series("train", index=pat.index)
    split.loc[p_val] = "val"
    split.loc[p_test] = "test"
    out = df.copy()
    out["split"] = out["patient"].map(split)
    check_no_leak(out)
    return out


def check_no_leak(df):
    """Ninguna paciente en más de una partición. Devuelve la cantidad de pacientes en >1 partición (0)."""
    n_split = df.groupby("patient")["split"].nunique()
    leaked = int((n_split > 1).sum())
    assert leaked == 0, f"{leaked} pacientes aparecen en más de una partición"
    return leaked


def table1(df):
    t = df.groupby("split").agg(Pacientes=("patient", "nunique"), Imagenes=("path", "size"),
                                pct_malignas=("label", lambda s: round(100 * s.mean(), 1)))
    return t.loc[SPLITS].astype(object).T


def preload_images(paths, img_size=224, pca_size=64, progress=True):
    """Lee cada imagen una sola vez: uint8 img_size² para la red y float32 pca_size² aplanada para PCA."""
    from tqdm.auto import tqdm
    paths = list(paths)
    X224 = np.zeros((len(paths), img_size, img_size), dtype=np.uint8)
    X64 = np.zeros((len(paths), pca_size * pca_size), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, disable=not progress, desc="Imágenes")):
        im = Image.open(p).convert("L")
        X224[i] = np.asarray(im.resize((img_size, img_size), Image.BILINEAR))
        X64[i] = np.asarray(im.resize((pca_size, pca_size), Image.BILINEAR), dtype=np.float32).ravel() / 255.0
    return X224, X64


def split_indices(df):
    return {s: np.where(df["split"].values == s)[0] for s in SPLITS}
