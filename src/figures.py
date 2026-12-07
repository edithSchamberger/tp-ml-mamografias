"""Figuras del paper (notebook, celda 28) y grilla de verificación de datos."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

from .metrics import youden_threshold  # noqa: E402

plt.rcParams.update({"font.size": 10, "figure.dpi": 110})


def fig1_learning_curves(runs, path):
    """Curvas de aprendizaje: media ± desvío entre semillas."""
    H = pd.concat([r["hist"].assign(semilla=s) for s, r in runs.items()])
    g = H.groupby("epoca")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, cols in [(ax[0], [("loss_train", "entrenamiento"), ("loss_val", "validación")]),
                    (ax[1], [("auc_train", "entrenamiento"), ("auc_val", "validación")])]:
        for col, lab in cols:
            mu, sd = g[col].mean(), g[col].std()
            a.plot(mu, label=lab)
            if len(runs) > 1:
                a.fill_between(mu.index, mu - sd, mu + sd, alpha=.2)
    ax[0].set(xlabel="Época", ylabel="Pérdida (entropía cruzada ponderada)")
    ax[1].set(xlabel="Época", ylabel="AUC")
    for a in ax:
        a.legend()
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)


def median_seed(runs, yt):
    aucs = {s: roc_auc_score(yt, r["p_test"]) for s, r in runs.items()}
    return sorted(aucs, key=aucs.get)[len(aucs) // 2]


def fig2_roc(yt, curves, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    for name, p in curves:
        fpr, tpr, _ = roc_curve(yt, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yt, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="1 − especificidad (FPR)", ylabel="Sensibilidad (TPR)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)


def fig3_confusion(yv, p_val, yt, p_test, path):
    thr = youden_threshold(yv, p_val)
    cm = confusion_matrix(yt, (p_test >= thr).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["benigna", "maligna"],
           yticklabels=["benigna", "maligna"], xlabel="Predicción", ylabel="Real")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)
    return thr, cm


def data_grid(df, path, n_per_class=16, seed=0):
    """Grilla de n_per_class recortes por clase (benigna arriba, maligna abajo)."""
    ncol = 8
    nrow = int(np.ceil(n_per_class / ncol))
    fig, axs = plt.subplots(2 * nrow, ncol, figsize=(2 * ncol, 2.3 * 2 * nrow))
    for c, name in [(0, "benigna"), (1, "MALIGNA")]:
        sub = df[df["label"] == c].sample(min(n_per_class, (df["label"] == c).sum()), random_state=seed)
        for k in range(nrow * ncol):
            ax = axs[c * nrow + k // ncol, k % ncol]
            ax.axis("off")
            if k < len(sub):
                r = sub.iloc[k]
                ax.imshow(Image.open(r["path"]).convert("L"), cmap="gray")
                ax.set_title(f"{name}\n{r['tipo']} · {r['patient']}", fontsize=7)
    plt.suptitle("Fila(s) superior(es): benignas · inferior(es): malignas. "
                 "Deben verse recortes de tejido, no máscaras binarias.", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
