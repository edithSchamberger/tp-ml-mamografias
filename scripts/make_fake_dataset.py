"""Genera un dataset FALSO con la misma estructura que la copia de Kaggle de CBIS-DDSM.

Sirve solo para probar que el código corre de punta a punta sin descargar los datos reales.
Las imágenes son sintéticas y los resultados que salgan con ellas no significan nada.

Uso:
    python scripts/make_fake_dataset.py CARPETA_DESTINO [--patients 120]
    python -m src.run_all --quick --data-root CARPETA_DESTINO --out results/prueba_fake

Reproduce dos rarezas de la copia real: en algunas filas el recorte figura en la columna de la máscara
(y viceversa), y una lesión no tiene recorte.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def uid(rng):
    return "1.3.6.1.4.1.9590.100.1.2." + "".join(rng.choice(list("0123456789"), 30))


def lesion_image(rng, malignant, size):
    h, w = size
    yy, xx = np.mgrid[:h, :w]
    img = rng.normal(110, 25, (h, w))
    cy, cx = h / 2 + rng.normal(0, h / 10), w / 2 + rng.normal(0, w / 10)
    r = min(h, w) * rng.uniform(0.15, 0.3)
    ang = np.arctan2(yy - cy, xx - cx)
    rad = r * (1 + (0.35 * np.sin(7 * ang + rng.uniform(0, 6)) if malignant else 0))   # bordes espiculados
    img += 70 * (np.hypot(yy - cy, xx - cx) < rad)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def mask_image(size):
    h, w = size
    yy, xx = np.mgrid[:h, :w]
    return Image.fromarray(((np.hypot(yy - h / 2, xx - w / 2) < min(h, w) / 4) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--patients", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    root = Path(args.out)
    (root / "csv").mkdir(parents=True, exist_ok=True)
    jpeg = root / "jpeg"

    tables = {f: [] for f in ["mass_case_description_train_set.csv", "mass_case_description_test_set.csv",
                              "calc_case_description_train_set.csv", "calc_case_description_test_set.csv"]}
    info = []
    n = 0
    for p in range(1, args.patients + 1):
        pid = f"P_{p:05d}"
        p_malig = rng.random() < 0.4
        for _ in range(rng.integers(1, 4)):
            tipo = rng.choice(["mass", "calc"])
            fname = f"{tipo}_case_description_{rng.choice(['train', 'test'])}_set.csv"
            malignant = p_malig and rng.random() < 0.8
            u_full, u_crop, u_mask = uid(rng), uid(rng), uid(rng)
            size = (int(rng.integers(80, 300)), int(rng.integers(80, 300)))
            for u, desc, im in [(u_crop, "cropped images", lesion_image(rng, malignant, size)),
                                (u_mask, "ROI mask images", mask_image(size))]:
                d = jpeg / u
                d.mkdir(parents=True, exist_ok=True)
                im.save(d / "1-1.jpg", quality=95)
                info.append(dict(SeriesInstanceUID=u, SeriesDescription=desc,
                                 image_path=f"CBIS-DDSM/jpeg/{u}/1-1.jpg"))
            n += 1
            crop_col = f"Case_{n}/{u_full}/{u_crop}/000000.dcm"
            mask_col = f"Case_{n}/{u_full}/{u_mask}/000001.dcm"
            if rng.random() < 0.1:                       # columnas cruzadas, como en la copia real
                crop_col, mask_col = mask_col, crop_col
            if n == 1:                                   # una lesión sin recorte
                crop_col = mask_col = f"Case_{n}/{u_full}/{uid(rng)}/000000.dcm"
            pathology = "MALIGNANT" if malignant else rng.choice(["BENIGN", "BENIGN_WITHOUT_CALLBACK"])
            tables[fname].append({"patient_id": pid, "pathology": pathology,
                                  "image file path": f"Case_{n}/{u_full}/{uid(rng)}/000000.dcm",
                                  "cropped image file path": crop_col, "ROI mask file path": mask_col})
    for f, rows in tables.items():
        pd.DataFrame(rows).to_csv(root / "csv" / f, index=False)
    pd.DataFrame(info).to_csv(root / "csv" / "dicom_info.csv", index=False)
    print(f"Dataset falso: {n} lesiones de {args.patients} pacientes en {os.path.abspath(root)}")


if __name__ == "__main__":
    main()
