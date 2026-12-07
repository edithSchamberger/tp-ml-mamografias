"""Baselines lineales (notebook, celdas 17 y 22): PCA + regresión logística.

PCA por SVD, centrado y sin escalar por píxel, con el 95 % de varianza explicada, ajustado solo con
entrenamiento. Regresión logística con pesos de clase ("balanced" = m / (2 m_c)) y regularización ℓ2;
C se elige por AUC de validación. Ambos baselines son deterministas.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def fit_pca_logreg(X, y, idx, var=0.95, C_grid=(1e-3, 1e-2, 1e-1, 1, 10, 100)):
    pca = PCA(n_components=var, svd_solver="full").fit(X[idx["train"]])
    Z = pca.transform(X)
    best = None
    grid = []
    for C in C_grid:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(Z[idx["train"]], y[idx["train"]])
        auc = roc_auc_score(y[idx["val"]], clf.predict_proba(Z[idx["val"]])[:, 1])
        grid.append(dict(C=C, auc_val=auc))
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    p = best[2].predict_proba(Z)[:, 1]
    return dict(k=int(pca.n_components_), C=best[1], p_val=p[idx["val"]], p_test=p[idx["test"]],
                grid=grid)


def extract_features(X224, device, batch_size=64, num_workers=2):
    """Vector de 512 dimensiones del pooling global de la ResNet-34 de ImageNet, sin reentrenar."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import models

    from .resnet import MamoDS

    m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    m = m.to(device).eval()
    dummy_y = np.zeros(len(X224), dtype=int)
    allds = DataLoader(MamoDS(X224, dummy_y, np.arange(len(X224)), train=False),
                       batch_size=batch_size, num_workers=num_workers)
    feats = []
    with torch.no_grad():
        for xb, _ in allds:
            feats.append(m(xb.to(device)).float().cpu())
    return torch.cat(feats).numpy()
