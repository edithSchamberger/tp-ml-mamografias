"""Reproduce todos los resultados del paper (equivale a correr el notebook de punta a punta).

Uso:
    python -m src.run_all --seeds 5            # corrida completa (GPU recomendada: ~30 min en una T4)
    python -m src.run_all --quick              # prueba rápida: 1 semilla, 2 épocas, sin estudio de 2 bloques

Opciones útiles: --data-root RUTA (si ya tenés los datos), --out CARPETA, --no-ablation,
--epochs N, --num-workers N.

Salidas (por defecto en results/reproduccion/, o results/quick/ con --quick):
  tabla1_dataset.csv, resultados_detalle.csv, tabla3_resultados.csv, tabla4_auc_por_semilla.csv,
  delong.csv, tabla5_bloques.csv, fig1_curvas_aprendizaje.png, fig2_roc.png, fig3_matriz_confusion.png,
  datos_para_el_paper.json  -> mismos nombres que el notebook.
  Además: historial_entrenamiento.csv (pérdida y AUC por época), epocas_elegidas.csv,
  predicciones.csv (probabilidades de val/test de cada modelo), dif_auc_bootstrap.csv (IC por paciente
  de la diferencia de AUC) y comparacion_con_paper.csv.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import Config, quick_config
from .data import load_cases, patient_split, preload_images, split_indices, summary, table1
from .download_data import resolve_data_root
from .metrics import bootstrap_auc_diff_ci, delong_test, evaluate

# Valores publicados en paper/Paper_TP_ML_final_v2.pdf (Tablas 1, 3, 4 y 5 y sección 4.4).
# Se usan solo para compararlos con lo que sale de esta corrida; nunca para ajustar nada.
PAPER = {
    "pacientes_train": 1096, "pacientes_val": 235, "pacientes_test": 235,
    "imagenes_train": 2501, "imagenes_val": 541, "imagenes_test": 525,
    "k_pca_pixeles": 37, "C_pca_pixeles": 0.01, "k_pca_features": 128, "C_pca_features": 0.1,
    "auc_test_resnet_media": 0.771, "auc_test_resnet_desvio": 0.005,
    "auc_test_pca_pixeles": 0.652, "auc_test_pca_features": 0.747,
    "auc_val_resnet_1bloque_media": 0.799, "auc_val_resnet_2bloques_media": 0.824,
    "auc_test_resnet_2bloques_media": 0.772,
}


def ms(v, d=3):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"


def versions():
    import sklearn
    import torch
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=None, help="cantidad de semillas (0..N-1); paper: 5")
    ap.add_argument("--quick", action="store_true", help="1 semilla, 2 épocas, sin estudio de 2 bloques")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-ablation", action="store_true", help="no correr el estudio de 2 bloques (Tabla 5)")
    ap.add_argument("--data-root", default=None, help="carpeta del dataset (si no, se descarga)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--num-workers", type=int, default=None,
                    help="workers del DataLoader (por defecto 2; 0 en Windows)")
    ap.add_argument("--device", default=None, help="cuda o cpu (por defecto, cuda si hay)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = quick_config() if args.quick else Config()
    if args.seeds is not None:
        cfg.seeds = list(range(args.seeds))
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.no_ablation:
        cfg.run_ablation = False
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    elif sys.platform == "win32":
        cfg.num_workers = 0          # en Windows los workers copian todas las imágenes en cada época
    out = Path(args.out or ("results/quick" if args.quick else "results/reproduccion"))
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from .baselines import extract_features, fit_pca_logreg
    from .figures import fig1_learning_curves, fig2_roc, fig3_confusion, median_seed
    from .resnet import ResNetTrainer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    if device == "cpu" and not args.quick:
        print("Aviso: sin GPU la corrida completa tarda muchas horas. Ver README (Colab).")
    print("Configuración:", cfg)
    t_start = time.time()

    # 1. Datos y partición por paciente
    df, cases = load_cases(resolve_data_root(args.data_root))
    info_datos = summary(df, cases)
    print(info_datos)
    df = patient_split(df, seed=cfg.split_seed)
    t1 = table1(df)
    t1.to_csv(out / "tabla1_dataset.csv")
    print(t1)

    # 2. Precarga
    X224, X64 = preload_images(df["path"], cfg.img_size, cfg.pca_size)
    y = df["label"].values
    groups = df["patient"].values
    idx = split_indices(df)
    yv, yt, gt = y[idx["val"]], y[idx["test"]], groups[idx["test"]]

    # 3. Baselines
    base_px = fit_pca_logreg(X64, y, idx, var=cfg.pca_var, C_grid=cfg.c_grid)
    print(f"PCA píxeles: k={base_px['k']}  C={base_px['C']}")
    F512 = extract_features(X224, device, num_workers=cfg.num_workers)
    base_ft = fit_pca_logreg(F512, y, idx, var=cfg.pca_var, C_grid=cfg.c_grid)
    print(f"PCA features: k={base_ft['k']}  C={base_ft['C']}")
    pd.DataFrame([dict(baseline=n, **g) for n, b in [("PCA píxeles", base_px), ("PCA features", base_ft)]
                  for g in b["grid"]]).to_csv(out / "baselines_grilla_C.csv", index=False)

    # 4. ResNet: cinco semillas (y estudio de 2 bloques)
    trainer = ResNetTrainer(X224, y, idx, cfg, device)
    print("Pesos de clase w_c = m/(2 m_c):", trainer.class_w.numpy().round(3))
    t0 = time.time()
    runs = {s: trainer.train(s, n_blocks=1) for s in cfg.seeds}
    t_resnet = (time.time() - t0) / 60
    print(f"Tiempo ResNet (1 bloque): {t_resnet:.1f} min")
    runs2 = {s: trainer.train(s, n_blocks=2) for s in cfg.seeds} if cfg.run_ablation else {}
    for R in (runs, runs2):            # los pesos no se guardan (ver .gitignore)
        for r in R.values():
            r.pop("model", None)

    hist = pd.concat([r["hist"].assign(bloques=b, semilla=s)
                      for b, R in [(1, runs), (2, runs2)] for s, r in R.items()])
    hist.to_csv(out / "historial_entrenamiento.csv", index=False)
    ep = pd.DataFrame([dict(bloques=b, semilla=s, mejor_epoca=r["best_epoch"],
                            auc_val_mejor=r["hist"]["auc_val"].max())
                       for b, R in [(1, runs), (2, runs2)] for s, r in R.items()])
    ep.to_csv(out / "epocas_elegidas.csv", index=False)

    # 5. Evaluación en test (una sola vez por modelo y semilla)
    rows = []
    for s, r in runs.items():
        rows.append(dict(modelo="ResNet (fine-tuning)", semilla=s, mejor_epoca=r["best_epoch"],
                         **evaluate(yv, r["p_val"], yt, r["p_test"], gt, n_boot=cfg.n_boot)))
    for name, b in [("PCA píxeles + RL", base_px), ("PCA features + RL", base_ft)]:
        rows.append(dict(modelo=name, semilla="-", k=b["k"], C=b["C"],
                         **evaluate(yv, b["p_val"], yt, b["p_test"], gt, n_boot=cfg.n_boot)))
    res = pd.DataFrame(rows)
    res.to_csv(out / "resultados_detalle.csv", index=False)

    t3 = []
    for mod, g in res.groupby("modelo", sort=False):
        t3.append({"Modelo": mod, "AUC": ms(g.auc_test),
                   "IC95 (bootstrap)": f"[{g.ic_lo.mean():.3f}; {g.ic_hi.mean():.3f}]",
                   "Sens.": ms(g.sens), "Espec.": ms(g.espec), "Espec. @ sens 90%": ms(g.espec_s90),
                   "Sens. @ sens 90%": ms(g.sens_s90)})
    t3 = pd.DataFrame(t3)
    t3.to_csv(out / "tabla3_resultados.csv", index=False)
    print(t3.to_string())

    t4 = pd.DataFrame({"ResNet": [roc_auc_score(yt, runs[s]["p_test"]) for s in cfg.seeds],
                       "PCA px": roc_auc_score(yt, base_px["p_test"]),
                       "PCA feat.": roc_auc_score(yt, base_ft["p_test"])},
                      index=[f"S{i + 1}" for i in range(len(cfg.seeds))]).T
    t4["Media"] = t4.mean(axis=1)
    t4 = t4.round(3)
    t4.to_csv(out / "tabla4_auc_por_semilla.csv")
    print(t4.to_string())

    dl, bd = [], []
    for s in cfg.seeds:
        for name, b in [("PCA px", base_px), ("PCA feat.", base_ft)]:
            (a1, a2), p = delong_test(yt, runs[s]["p_test"], b["p_test"])
            dl.append(dict(semilla=s, comparacion=f"ResNet vs {name}", auc_resnet=a1, auc_base=a2, p_valor=p))
            bd.append(dict(semilla=s, comparacion=f"ResNet vs {name}",
                           **bootstrap_auc_diff_ci(yt, runs[s]["p_test"], b["p_test"], gt, n_boot=cfg.n_boot)))
    dl = pd.DataFrame(dl).round(4)
    dl.to_csv(out / "delong.csv", index=False)
    print(dl.to_string())
    bd = pd.DataFrame(bd).round(4)
    bd.to_csv(out / "dif_auc_bootstrap.csv", index=False)
    print("IC 95 % por bootstrap de pacientes de la diferencia de AUC:\n" + bd.to_string())

    if cfg.run_ablation:
        t5 = pd.DataFrame({
            "Bloques entrenables": ["1 (último)", "2 (últimos dos)"],
            "AUC val.": [ms([roc_auc_score(yv, R[s]["p_val"]) for s in cfg.seeds]) for R in (runs, runs2)],
            "AUC test": [ms([roc_auc_score(yt, R[s]["p_test"]) for s in cfg.seeds]) for R in (runs, runs2)]})
        t5.to_csv(out / "tabla5_bloques.csv", index=False)
        print(t5.to_string())

    # Predicciones (para análisis posteriores sin reentrenar)
    pred = []
    for split in ["val", "test"]:
        base = df.iloc[idx[split]][["patient", "tipo", "label", "path"]].reset_index(drop=True)
        base["split"] = split
        base["path"] = base["path"].map(lambda p: Path(p).name if p else p)
        cols = {"pca_pixeles": base_px[f"p_{split}"], "pca_features": base_ft[f"p_{split}"]}
        cols.update({f"resnet_1b_s{s}": r[f"p_{split}"] for s, r in runs.items()})
        cols.update({f"resnet_2b_s{s}": r[f"p_{split}"] for s, r in runs2.items()})
        pred.append(pd.concat([base, pd.DataFrame(cols)], axis=1))
    pd.concat(pred).to_csv(out / "predicciones.csv", index=False)

    # 6. Figuras
    fig1_learning_curves(runs, out / "fig1_curvas_aprendizaje.png")
    s_med = median_seed(runs, yt)
    fig2_roc(yt, [("ResNet (fine-tuning)", runs[s_med]["p_test"]), ("PCA features + RL", base_ft["p_test"]),
                  ("PCA píxeles + RL", base_px["p_test"])], out / "fig2_roc.png")
    thr, cm = fig3_confusion(yv, runs[s_med]["p_val"], yt, runs[s_med]["p_test"], out / "fig3_matriz_confusion.png")
    print(f"Semilla usada en Fig. 2 y 3: {s_med}  |  umbral de Youden: {thr:.3f}  |  matriz: {cm.tolist()}")

    # 7. Datos para el paper y comparación con lo publicado
    info_paper = {
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "modo": "quick" if args.quick else "completo", "config": vars(cfg) | {"seeds": cfg.seeds},
        "k_pca_pixeles": base_px["k"], "C_pca_pixeles": base_px["C"],
        "k_pca_features": base_ft["k"], "C_pca_features": base_ft["C"],
        "imagenes": len(df), "pacientes": int(df["patient"].nunique()), **info_datos,
        "epocas_elegidas_1bloque": {int(s): r["best_epoch"] for s, r in runs.items()},
        "epocas_elegidas_2bloques": {int(s): r["best_epoch"] for s, r in runs2.items()},
        "semilla_fig2_fig3": int(s_med), "umbral_youden_fig3": float(thr), "matriz_confusion_fig3": cm.tolist(),
        "minutos_resnet_1bloque": round(t_resnet, 1), "minutos_total": round((time.time() - t_start) / 60, 1),
        "versiones": versions(),
    }
    (out / "datos_para_el_paper.json").write_text(json.dumps(info_paper, indent=2, ensure_ascii=False, default=str),
                                                  encoding="utf-8")

    obtained = {
        **{f"pacientes_{s}": int(t1.loc["Pacientes", s]) for s in ["train", "val", "test"]},
        **{f"imagenes_{s}": int(t1.loc["Imagenes", s]) for s in ["train", "val", "test"]},
        "k_pca_pixeles": base_px["k"], "C_pca_pixeles": base_px["C"],
        "k_pca_features": base_ft["k"], "C_pca_features": base_ft["C"],
        "auc_test_resnet_media": float(t4.loc["ResNet"].drop("Media").mean()),
        "auc_test_resnet_desvio": float(np.std([roc_auc_score(yt, r["p_test"]) for r in runs.values()], ddof=1))
        if len(runs) > 1 else float("nan"),
        "auc_test_pca_pixeles": roc_auc_score(yt, base_px["p_test"]),
        "auc_test_pca_features": roc_auc_score(yt, base_ft["p_test"]),
        "auc_val_resnet_1bloque_media": float(np.mean([roc_auc_score(yv, r["p_val"]) for r in runs.values()])),
    }
    if runs2:
        obtained["auc_val_resnet_2bloques_media"] = float(np.mean([roc_auc_score(yv, r["p_val"]) for r in runs2.values()]))
        obtained["auc_test_resnet_2bloques_media"] = float(np.mean([roc_auc_score(yt, r["p_test"]) for r in runs2.values()]))
    cmp = pd.DataFrame([dict(metrica=k, paper=v, esta_corrida=obtained.get(k, np.nan)) for k, v in PAPER.items()])
    cmp["diferencia"] = cmp["esta_corrida"] - cmp["paper"]
    cmp.to_csv(out / "comparacion_con_paper.csv", index=False)
    print("\nComparación con el paper (no se ajusta nada; solo se informa):")
    print(cmp.round(4).to_string(index=False))
    if args.quick:
        print("\n(Modo --quick: los números NO son comparables con el paper.)")
    print(f"\nResultados en {out.resolve()}")


if __name__ == "__main__":
    main()
