"""Métricas (notebook, celda 15): umbrales, sensibilidad/especificidad, bootstrap por paciente y DeLong.

Agregado respecto del notebook: bootstrap_auc_diff_ci, un IC por bootstrap de PACIENTES para la
diferencia de AUC entre dos modelos evaluados sobre las mismas imágenes. A diferencia del test de
DeLong, no supone que las imágenes son independientes (hay varias lesiones/proyecciones por paciente).
"""
import numpy as np
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def threshold_at_sensitivity(y, p, target=0.90):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr >= target)]          # primer umbral que alcanza la sensibilidad


def sens_spec(y, p, thr):
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
    return tp / (tp + fn), tn / (tn + fp)


def _patient_index(groups):
    pats = np.unique(groups)
    return pats, {g: np.where(groups == g)[0] for g in pats}


def bootstrap_auc_ci(y, p, groups, n_boot=1000, seed=0):
    # remuestrea PACIENTES (no imágenes), con reposición
    rng = np.random.default_rng(seed)
    pats, by_pat = _patient_index(groups)
    aucs = []
    for _ in range(n_boot):
        ii = np.concatenate([by_pat[g] for g in rng.choice(pats, len(pats), replace=True)])
        if len(np.unique(y[ii])) == 2:
            aucs.append(roc_auc_score(y[ii], p[ii]))
    return np.percentile(aucs, [2.5, 97.5])


def bootstrap_auc_diff_ci(y, p1, p2, groups, n_boot=1000, seed=0):
    """IC 95 % percentil de AUC(p1) − AUC(p2), remuestreando pacientes (las mismas para ambos modelos).

    Devuelve dict con la diferencia observada, el IC, la fracción de remuestreos con diferencia ≤ 0 y un
    p bilateral aproximado, 2·min(P(d ≤ 0), P(d ≥ 0)), acotado a 1.
    """
    rng = np.random.default_rng(seed)
    pats, by_pat = _patient_index(groups)
    diffs = []
    for _ in range(n_boot):
        ii = np.concatenate([by_pat[g] for g in rng.choice(pats, len(pats), replace=True)])
        if len(np.unique(y[ii])) == 2:
            diffs.append(roc_auc_score(y[ii], p1[ii]) - roc_auc_score(y[ii], p2[ii]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    frac_le0 = float((diffs <= 0).mean())
    frac_ge0 = float((diffs >= 0).mean())
    return dict(dif_auc=roc_auc_score(y, p1) - roc_auc_score(y, p2), ic_lo=lo, ic_hi=hi,
                frac_dif_le_0=frac_le0, p_bilateral_aprox=min(1.0, 2 * min(frac_le0, frac_ge0)),
                n_boot_validos=len(diffs))


def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong_test(y, p1, p2):
    # Test de DeLong para dos AUC correlacionados (mismas imágenes), algoritmo de Sun y Xu (2014).
    # Supone observaciones independientes: ver bootstrap_auc_diff_ci para la versión por paciente.
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    n = len(y) - m
    P = np.vstack([p1, p2])[:, order]
    tx = np.array([_midrank(r[:m]) for r in P])
    ty = np.array([_midrank(r[m:]) for r in P])
    tz = np.array([_midrank(r) for r in P])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    l = np.array([1, -1])
    var = l @ S @ l
    if var <= 0:
        return aucs, 1.0                           # modelos con predicciones idénticas
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs, 2 * norm.sf(abs(z))


def evaluate(y_val, p_val, y_test, p_test, groups_test, n_boot=1000):
    # umbrales elegidos en VALIDACIÓN, aplicados una sola vez en TEST
    t_y = youden_threshold(y_val, p_val)
    t_s = threshold_at_sensitivity(y_val, p_val, 0.90)
    se, sp = sens_spec(y_test, p_test, t_y)
    se90, sp90 = sens_spec(y_test, p_test, t_s)
    lo, hi = bootstrap_auc_ci(y_test, p_test, groups_test, n_boot=n_boot)
    return dict(auc_val=roc_auc_score(y_val, p_val), auc_test=roc_auc_score(y_test, p_test),
                ic_lo=lo, ic_hi=hi, thr_youden=t_y, sens=se, espec=sp,
                thr_s90=t_s, sens_s90=se90, espec_s90=sp90)
