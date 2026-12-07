"""Extrae los resultados guardados en las salidas del notebook ejecutado en Colab.

Uso:
    python scripts/extract_notebook_results.py [notebooks/original/TP_ML_mamografias.ipynb] [results/colab_original]

No recalcula nada: copia tablas, figuras y el JSON tal como quedaron en las salidas, y convierte el
log impreso del entrenamiento (celda "Entrenamiento con 5 semillas") en CSV. De ese log salen las
épocas elegidas por semilla y la evolución de la pérdida de validación, que el notebook no guardó
en ningún archivo (el DataFrame `hist` solo vivía en memoria).

Limitaciones: el log solo tiene loss_train, loss_val y AUC de validación redondeados a 3 decimales
(no tiene AUC de entrenamiento), y las predicciones por imagen no se guardaron, así que el IC
bootstrap de la diferencia de AUC requiere volver a correr el modelo (ver README).
"""
import base64
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cur, self.cell, self.inside = [], None, None, False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cur = []
        elif tag in ("td", "th"):
            self.cell, self.inside = "", True

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cur is not None:
            self.cur.append(self.cell.strip())
            self.inside = False
        elif tag == "tr" and self.cur is not None:
            self.rows.append(self.cur)
            self.cur = None

    def handle_data(self, data):
        if self.inside:
            self.cell += data


def html_table(html):
    p = _Table()
    p.feed(html)
    rows = [r for r in p.rows if any(c for c in r)]
    header, body = rows[0], rows[1:]
    # pandas pone el nombre del índice en una segunda fila de encabezado; se descarta
    body = [r for r in body if len(r) == len(header)]
    return pd.DataFrame(body, columns=header)


LOG_RE = re.compile(r"semilla (\d+) \| época\s+(\d+) \| loss ([\d.]+)/([\d.]+) \| AUC val ([\d.]+)")


def main():
    nb_path = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks/original/TP_ML_mamografias.ipynb")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/colab_original")
    out.mkdir(parents=True, exist_ok=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]

    def cell_with(text):
        hits = [c for c in code if text in "".join(c["source"])]
        assert len(hits) == 1, f"no encontré una única celda con {text!r}"
        return hits[0]

    def htmls(cell):
        return ["".join(o["data"]["text/html"]) for o in cell.get("outputs", []) if "text/html" in o.get("data", {})]

    def pngs(cell):
        return [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]

    # Tablas
    html_table(htmls(cell_with("t1 = table1(df)"))[0]).to_csv(out / "tabla1_dataset.csv", index=False)
    names = ["tabla3_resultados.csv", "tabla4_auc_por_semilla.csv", "delong.csv", "tabla5_bloques.csv"]
    for name, h in zip(names, htmls(cell_with("res = pd.DataFrame(rows)"))):
        t = html_table(h)
        if t.columns[0] == "":
            t = t.iloc[:, 1:] if name != "tabla4_auc_por_semilla.csv" else t.rename(columns={"": "modelo"})
        t.to_csv(out / name, index=False)

    # JSON con los datos para el paper
    txt = "".join("".join(o.get("text", "")) for o in cell_with("info_paper = {").get("outputs", []))
    j = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
    (out / "datos_para_el_paper.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figuras (a la resolución con que se mostraron en el notebook, no a 300 dpi)
    for name, b64 in zip(["fig1_curvas_aprendizaje.png", "fig2_roc.png", "fig3_matriz_confusion.png"],
                         pngs(cell_with("Figura 1"))):
        (out / name).write_bytes(base64.b64decode(b64))
    (out / "control_visual_12_recortes.png").write_bytes(base64.b64decode(pngs(cell_with("df.sample(12"))[0]))

    # Log de entrenamiento -> CSV
    train_cell = cell_with("runs = {s: train_resnet")
    log = "".join("".join(o.get("text", "")) for o in train_cell["outputs"] if o.get("output_type") == "stream")
    before, _, after = log.partition("Tiempo:")
    recs = []
    for bloques, part in [(1, before), (2, after)]:
        for s, ep, lt, lv, av in LOG_RE.findall(part):
            recs.append(dict(bloques=bloques, semilla=int(s), epoca=int(ep), loss_train=float(lt),
                             loss_val=float(lv), auc_val=float(av)))
    hist = pd.DataFrame(recs)
    assert len(hist) == 2 * 5 * 15, f"esperaba 150 filas en el log, hay {len(hist)}"
    hist.to_csv(out / "log_entrenamiento.csv", index=False)

    # Épocas elegidas = primera época con el máximo AUC de validación (igual que np.argmax en el notebook).
    # Ojo: el log está redondeado a 3 decimales; si hubiera empates en el log se marcan.
    rows = []
    for (b, s), g in hist.groupby(["bloques", "semilla"]):
        best = g["auc_val"].max()
        rows.append(dict(bloques=b, semilla=s, mejor_epoca=int(g.loc[g["auc_val"].idxmax(), "epoca"]),
                         auc_val_mejor=best, empate_en_log=int((g["auc_val"] == best).sum() > 1)))
    pd.DataFrame(rows).to_csv(out / "epocas_elegidas.csv", index=False)

    # Pérdida y AUC de validación promedio por época (lo que muestra la Figura 1)
    mean = hist[hist.bloques == 1].groupby("epoca")[["loss_train", "loss_val", "auc_val"]].agg(["mean", "std"])
    mean.columns = [f"{a}_{b}" for a, b in mean.columns]
    mean.round(4).to_csv(out / "curvas_promedio_1bloque.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    print(mean.round(3).to_string())
    print(f"\nArchivos en {out}")


if __name__ == "__main__":
    main()
