"""Descarga de CBIS-DDSM (copia en JPEG de Kaggle) con kagglehub.

Uso:
    python -m src.download_data

Credenciales (propias, NUNCA dentro del repositorio). Cualquiera de estas opciones:
  * archivo ~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token), o
  * variables de entorno KAGGLE_USERNAME y KAGGLE_KEY.

kagglehub guarda los datos en su caché (por defecto ~/.cache/kagglehub). Para elegir otra carpeta,
definí KAGGLEHUB_CACHE antes de correr. El script imprime la ruta final, que es la que se pasa a
run_all / check_data con --data-root. También se guarda en .data_root (ignorado por Git) para que
esos comandos la encuentren solos.

Licencia de los datos: CC BY 3.0. Citar Lee et al. (2017) y Sawyer Lee et al. (2016), ver README.
"""
import argparse
import os
from pathlib import Path

from .config import KAGGLE_DATASET

DATA_ROOT_FILE = Path(__file__).resolve().parent.parent / ".data_root"


def has_credentials() -> bool:
    home = Path.home() / ".kaggle"
    return (bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
            or bool(os.environ.get("KAGGLE_API_TOKEN"))
            or (home / "kaggle.json").exists() or (home / "access_token").exists()
            or Path("/kaggle/input").exists())          # Colab/Kaggle: caché montada


def download() -> str:
    import kagglehub
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    DATA_ROOT_FILE.write_text(str(path), encoding="utf-8")
    return str(path)


def resolve_data_root(data_root: str | None) -> str:
    """Ruta explícita > .data_root guardado por download_data > descarga con kagglehub."""
    if data_root:
        return data_root
    if DATA_ROOT_FILE.exists():
        p = DATA_ROOT_FILE.read_text(encoding="utf-8").strip()
        if Path(p).exists():
            return p
    return download()


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if not has_credentials():
        print("Aviso: no encontré credenciales de Kaggle (~/.kaggle/kaggle.json o KAGGLE_USERNAME/"
              "KAGGLE_KEY). kagglehub puede pedirlas o fallar.")
    path = download()
    print("Datos en:", path)


if __name__ == "__main__":
    main()
