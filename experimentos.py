#!/usr/bin/env python3

# ============================================================
# Entrena los experimentos de experimentos.yaml, los evalúa en
# test y guarda las métricas en resultados/.
#
# Uso:
#   python experimentos.py                          # todos
#   python experimentos.py --solo y11_5clases_roi_1344
#   python experimentos.py --solo NOMBRE --forzar   # reentrenar
#   python experimentos.py --sin-entrenar           # solo evaluar
#
# Genera:
#   resultados/metricas.csv            # una fila por experimento
#   resultados/metricas_por_clase.csv  # una fila por experimento y clase
# ============================================================

import argparse
import csv
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs" # ruta absoluta
RESULTADOS = BASE / "resultados"


def cargar_config(ruta):
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    comun = cfg.get("comun", {})
    experimentos = []
    for exp in cfg["experimentos"]:
        params = {**comun, **{k: v for k, v in exp.items()
                              if k not in ("nombre", "descripcion", "modelo", "datos")}}
        experimentos.append({
            "nombre": exp["nombre"],
            "descripcion": exp.get("descripcion", ""),
            "modelo": exp["modelo"],
            "datos": str((BASE / exp["datos"]).resolve()),
            "params": params,
        })
    return experimentos


def entrenar(exp):
    carpeta = RUNS / exp["nombre"]
    print(f"\n>>> Entrenando {exp['nombre']}  ({exp['modelo']}, imgsz={exp['params'].get('imgsz')})")
    inicio = time.perf_counter()
    YOLO(exp["modelo"]).train(
        data=exp["datos"],
        project=str(RUNS),
        name=exp["nombre"],
        exist_ok=True,
        plots=True,
        **exp["params"],
    )
    minutos = (time.perf_counter() - inicio) / 60
    (carpeta / "tiempo_entrenamiento_min.txt").write_text(f"{minutos:.2f}\n")


def leer_historial(carpeta):
    """Devuelve (épocas realizadas, mejor época) a partir de results.csv."""
    ruta = carpeta / "results.csv"
    if not ruta.exists():
        return None, None
    with open(ruta, encoding="utf-8") as f:
        filas = [{k.strip(): v for k, v in fila.items()} for fila in csv.DictReader(f)]
    if not filas:
        return 0, None
    columna = "metrics/mAP50-95(B)"
    mejor = max(filas, key=lambda fila: float(fila.get(columna, 0) or 0))
    return len(filas), int(float(mejor["epoch"]))


def evaluar(exp):
    carpeta = RUNS / exp["nombre"]
    pesos = carpeta / "weights" / "best.pt"
    if not pesos.exists():
        print(f"AVISO: {exp['nombre']} no tiene best.pt, se omite")
        return None, []

    print(f"\n>>> Evaluando {exp['nombre']} en test")
    p = exp["params"]
    m = YOLO(str(pesos)).val(
        data=exp["datos"],
        split="test",
        imgsz=p.get("imgsz", 640),
        batch=p.get("batch", 16),
        device=p.get("device", 0),
        project=str(RUNS),
        name=f"{exp['nombre']}_test",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    epocas, mejor_epoca = leer_historial(carpeta)
    tiempo = carpeta / "tiempo_entrenamiento_min.txt"

    fila = {
        "experimento": exp["nombre"],
        "descripcion": exp["descripcion"],
        "modelo": exp["modelo"],
        "imgsz": p.get("imgsz", 640),
        "clases": len(m.names),
        "epocas": epocas,
        "mejor_epoca": mejor_epoca,
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "inferencia_ms": round(float(m.speed["inference"]), 2),
        "entrenamiento_min": tiempo.read_text().strip() if tiempo.exists() else "",
    }

    por_clase = []
    for pos, idx in enumerate(m.box.ap_class_index):
        por_clase.append({
            "experimento": exp["nombre"],
            "clase": m.names[int(idx)],
            "precision": round(float(m.box.p[pos]), 4),
            "recall": round(float(m.box.r[pos]), 4),
            "mAP50": round(float(m.box.ap50[pos]), 4),
            "mAP50_95": round(float(m.box.ap[pos]), 4),
        })
    return fila, por_clase


def guardar_csv(ruta, filas):
    if not filas:
        return
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)
    print(f"Guardado: {ruta}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "experimentos.yaml"))
    parser.add_argument("--solo", nargs="*", help="nombres de experimentos a entrenar")
    parser.add_argument("--forzar", action="store_true", help="reentrenar aunque exista best.pt")
    parser.add_argument("--sin-entrenar", action="store_true", help="solo evaluar")
    args = parser.parse_args()

    experimentos = cargar_config(args.config)
    RESULTADOS.mkdir(exist_ok=True)

    for exp in experimentos:
        if args.sin_entrenar or (args.solo and exp["nombre"] not in args.solo):
            continue
        hecho = (RUNS / exp["nombre"] / "weights" / "best.pt").exists()
        if hecho and not args.forzar:
            print(f"Ya entrenado: {exp['nombre']} (usa --forzar para repetir)")
            continue
        entrenar(exp)

    # Se evalúan todos los experimentos que tengan pesos,
    # para que los CSV siempre estén completos.
    filas, filas_clase = [], []
    for exp in experimentos:
        fila, por_clase = evaluar(exp)
        if fila:
            filas.append(fila)
            filas_clase.extend(por_clase)

    guardar_csv(RESULTADOS / "metricas.csv", filas)
    guardar_csv(RESULTADOS / "metricas_por_clase.csv", filas_clase)

    print("\nRESUMEN (test)")
    print(f"{'experimento':28s} {'P':>6s} {'R':>6s} {'mAP50':>6s} {'mAP50-95':>8s}")
    for f in filas:
        print(f"{f['experimento']:28s} {f['precision']:6.3f} {f['recall']:6.3f} "
              f"{f['mAP50']:6.3f} {f['mAP50_95']:8.3f}")


if __name__ == "__main__":
    main()
