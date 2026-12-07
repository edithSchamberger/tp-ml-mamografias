"""Verificación de la preparación de datos.

Uso:
    python -m src.check_data [--data-root RUTA] [--out results/verificacion_datos]

1. Grilla con 16 recortes de cada clase, para confirmar a ojo que son recortes de lesiones y no
   máscaras de ROI (en la copia de Kaggle esas columnas a veces están cruzadas).
2. Control automático: una máscara de ROI es casi binaria (píxeles en 0 o 255). Se marca cualquier
   imagen usada con más del 95 % de píxeles extremos o con 2 valores distintos o menos.
3. Partición por paciente: se confirma que ninguna paciente quede en dos particiones.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from .config import Config
from .data import check_no_leak, load_cases, patient_split, summary, table1
from .download_data import resolve_data_root
from .figures import data_grid


def mask_score(path, size=128):
    a = np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST))
    extreme = float(((a <= 5) | (a >= 250)).mean())
    return extreme, int(len(np.unique(a)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="results/verificacion_datos")
    ap.add_argument("--n", type=int, default=16, help="imágenes por clase en la grilla")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config()

    df, cases = load_cases(resolve_data_root(args.data_root))
    info = summary(df, cases)
    print(json.dumps(info, indent=2, ensure_ascii=False))

    df = patient_split(df, seed=cfg.split_seed)
    info["pacientes_en_mas_de_una_particion"] = check_no_leak(df)
    t1 = table1(df)
    print(t1)
    t1.to_csv(out / "tabla1_dataset.csv")

    scores = [mask_score(p) for p in tqdm(df["path"], desc="Control de máscaras")]
    df["frac_pixeles_extremos"] = [s[0] for s in scores]
    df["valores_distintos"] = [s[1] for s in scores]
    sospechosas = df[(df["frac_pixeles_extremos"] > 0.95) | (df["valores_distintos"] <= 2)]
    info["sospechosas_de_ser_mascara"] = int(len(sospechosas))
    sospechosas[["patient", "tipo", "label", "path", "frac_pixeles_extremos", "valores_distintos"]].to_csv(
        out / "sospechosas_mascara.csv", index=False)

    data_grid(df, out / "grilla_16_por_clase.png", n_per_class=args.n, seed=0)
    (out / "verificacion.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPacientes en más de una partición: {info['pacientes_en_mas_de_una_particion']}")
    print(f"Imágenes sospechosas de ser máscara: {info['sospechosas_de_ser_mascara']}")
    print(f"Grilla en {out / 'grilla_16_por_clase.png'}")


if __name__ == "__main__":
    main()
