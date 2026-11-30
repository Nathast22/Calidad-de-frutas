"""
Mide los modelos clásicos guardados sobre train y validación para analizar sobreajuste.

Ejecutar desde la raíz del repositorio (necesita models_saved/*.joblib):
    .venv/Scripts/python.exe src/evaluation/metricas_train_clasicos.py

Reutiliza la carga de datos de src/training/train_classical.ipynb (mismo join
de características y split) y escribe:
    results/metrics/classical_models_train_val.json
"""
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "src" / "training" / "train_classical.ipynb"
OUT = ROOT / "results" / "metrics" / "classical_models_train_val.json"

# Ejecuta solo las celdas que definen rutas y la función de carga (no entrena nada).
cells = [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
ns = {}
import os  # noqa: E402
os.chdir(ROOT)
for c in cells:
    src = "".join(c["source"])
    if "def load_shared_dataset" in src or "ROOT = Path.cwd()" in src:
        exec(src, ns)

data, feature_columns, _ = ns["load_shared_dataset"]()
# Segmentación fallida: GrabCut no encontró fruta y todas las características quedan en 0.
data["seg_failed"] = (data[feature_columns].abs().sum(axis=1) == 0)


def scores(y, p):
    return {
        "rows": int(len(y)),
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "f1_macro": f1_score(y, p, average="macro"),
    }


result = {"segmentation_failed_rows": {
    part: int(data.loc[data["split"] == part, "seg_failed"].sum()) for part in ("train", "val", "test")
}}
for name in ("baseline", "svm_linear", "random_forest"):
    model = joblib.load(ROOT / "models_saved" / f"{name}.joblib")
    result[name] = {}
    for part in ("train", "val", "test"):
        d = data[data["split"] == part]
        y, p = d["label"].to_numpy(dtype=int), model.predict(d[feature_columns])
        result[name][part] = scores(y, p)
        ok = ~d["seg_failed"].to_numpy()
        result[name][part + "_segmentation_ok"] = scores(y[ok], p[ok])
        result[name][part + "_segmentation_failed_errors"] = int((y[~ok] != p[~ok]).sum())
        result[name][part + "_total_errors"] = int((y != p).sum())
    print(name, {k: (round(v["f1_macro"], 4) if isinstance(v, dict) else v) for k, v in result[name].items()})
print(result["segmentation_failed_rows"])

OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("creado:", OUT.relative_to(ROOT))
