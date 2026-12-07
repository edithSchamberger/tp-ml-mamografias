"""Hiperparámetros y constantes. Los valores por defecto son los del notebook (celda 4) y del paper (Tabla 2)."""
from dataclasses import dataclass, field

KAGGLE_DATASET = "awsaf49/cbis-ddsm-breast-cancer-image-dataset"

# Media y desvío de ImageNet (normalización de la entrada de la ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Config:
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])  # semillas del entrenamiento
    split_seed: int = 42             # semilla de la partición por paciente (queda fija)
    img_size: int = 224              # entrada de la ResNet
    pca_size: int = 64               # lado de la imagen para PCA sobre píxeles
    epochs: int = 15
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    c_grid: list = field(default_factory=lambda: [1e-3, 1e-2, 1e-1, 1, 10, 100])
    pca_var: float = 0.95            # varianza explicada que debe alcanzar PCA
    n_boot: int = 1000               # remuestreos de pacientes en el bootstrap
    run_ablation: bool = True        # Tabla 5: repetir con 2 bloques descongelados
    num_workers: int = 2             # DataLoader; en Windows/CPU conviene 0


def quick_config(**overrides) -> Config:
    """Variante rápida para comprobar que todo corre: 1 semilla, 2 épocas, sin estudio de 2 bloques.

    Los números que produce NO son comparables con los del paper.
    """
    cfg = Config(seeds=[0], epochs=2, n_boot=200, run_ablation=False)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
