#!/usr/bin/env python3

# ============================================================
# Genera las gráficas para la presentación a partir de:
#   resultados/metricas.csv
#   resultados/metricas_por_clase.csv
#   runs/<experimento>/results.csv   (curvas de entrenamiento)
#
# Uso:
#   python graficas.py
#   python graficas.py --solo y11_5clases y11_5clases_roi   # elegir cuáles
#
# Salida (PNG, fondo blanco, listas para PowerPoint):
#   resultados/graficas/01_metricas_test.png
#   resultados/graficas/02_map50_por_clase.png
#   resultados/graficas/03_curvas_map50.png
# ============================================================

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
RESULTADOS = BASE / "resultados"
SALIDA = RESULTADOS / "graficas"

# Paleta categórica validada (orden fijo; cada experimento
# conserva su color en todas las gráficas).
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXTO = "#191919"
TEXTO_2 = "#666666"
REJILLA = "#e5e5e5"

plt.rcParams.update({
    "font.size": 12,
    "axes.edgecolor": REJILLA,
    "axes.labelcolor": TEXTO_2,
    "axes.titlecolor": TEXTO,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": REJILLA,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
})


def leer_csv(ruta):
    if not ruta.exists():
        return []
    with open(ruta, encoding="utf-8") as f:
        return [{k.strip(): v for k, v in fila.items()} for fila in csv.DictReader(f)]


def numero(valor):
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


def etiqueta(fila):
    """Texto corto para el eje: descripción si existe, si no el nombre."""
    return fila.get("descripcion") or fila["experimento"]


def leyenda(fig, filas, colores):
    manejadores = [plt.Rectangle((0, 0), 1, 1, color=colores[f["experimento"]]) for f in filas]
    fig.legend(manejadores, [f"{f['experimento']}  ({etiqueta(f)})" for f in filas],
               loc="lower center", ncol=2, fontsize=10, labelcolor=TEXTO)


def grafica_metricas(filas, colores):
    paneles = [
        ("mAP50", "mAP50", "{:.2f}", (0, 1)),
        ("recall", "Recall", "{:.2f}", (0, 1)),
        ("precision", "Precisión", "{:.2f}", (0, 1)),
        ("mAP50_95", "mAP50-95", "{:.2f}", (0, 1)),
        ("inferencia_ms", "Inferencia (ms/imagen)", "{:.1f}", None),
        ("entrenamiento_min", "Entrenamiento (min)", "{:.1f}", None),
    ]
    fig, ejes = plt.subplots(2, 3, figsize=(15, 9))
    x = range(len(filas))

    for ax, (clave, titulo, formato, limites) in zip(ejes.flat, paneles):
        valores = [numero(f.get(clave)) for f in filas]
        alturas = [v if v is not None else 0 for v in valores]
        ax.bar(x, alturas, width=0.7,
               color=[colores[f["experimento"]] for f in filas],
               edgecolor="white", linewidth=2)
        for i, v in enumerate(valores):
            texto = formato.format(v) if v is not None else "s/d"
            ax.annotate(texto, (i, alturas[i]), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color=TEXTO)
        ax.set_title(titulo, loc="left")
        ax.set_xticks([])
        if limites:
            ax.set_ylim(*limites)
        else:
            ax.set_ylim(0, max(alturas + [1e-9]) * 1.18)

    fig.suptitle("Métricas en el conjunto de test", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", color=TEXTO)
    leyenda(fig, filas, colores)
    filas_leyenda = (len(filas) + 1) // 2
    fig.tight_layout(rect=(0, 0.04 + 0.035 * filas_leyenda, 1, 0.96))
    return fig


def grafica_por_clase(filas, por_clase, colores):
    # Solo experimentos multiclase que hayan detectado algo
    # (un modelo con todo a 0 no aporta nada a esta gráfica).
    con_resultado = {p["experimento"] for p in por_clase if (numero(p["mAP50"]) or 0) > 0}
    multiclase = [f for f in filas
                  if int(float(f.get("clases", 1))) > 1 and f["experimento"] in con_resultado]
    if not multiclase:
        return None

    nombres_multiclase = {f["experimento"] for f in multiclase}
    clases = []
    for fila in por_clase:
        if fila["experimento"] in nombres_multiclase and fila["clase"] not in clases:
            clases.append(fila["clase"])

    valores = {(f["experimento"], f["clase"]): numero(f["mAP50"]) for f in por_clase}
    n = len(multiclase)
    ancho = 0.8 / n

    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, exp in enumerate(multiclase):
        posiciones = [c + (i - (n - 1) / 2) * ancho for c in range(len(clases))]
        alturas = [valores.get((exp["experimento"], c)) or 0 for c in clases]
        ax.bar(posiciones, alturas, width=ancho, color=colores[exp["experimento"]],
               edgecolor="white", linewidth=2,
               label=f"{exp['experimento']}  ({etiqueta(exp)})")
        for x, h in zip(posiciones, alturas):
            ax.annotate(f"{h:.2f}", (x, h), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXTO)

    ax.set_xticks(range(len(clases)))
    ax.set_xticklabels(clases, color=TEXTO)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mAP50 (test)")
    ax.set_title("mAP50 por clase en test", loc="left", fontsize=16)
    ax.legend(loc="upper left", fontsize=10, labelcolor=TEXTO)
    fig.tight_layout()
    return fig


def grafica_curvas(filas, colores):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    dibujadas = 0
    for f in filas:
        historial = leer_csv(RUNS / f["experimento"] / "results.csv")
        if not historial:
            continue
        epocas = [numero(h["epoch"]) for h in historial]
        map50 = [numero(h.get("metrics/mAP50(B)")) for h in historial]
        ax.plot(epocas, map50, color=colores[f["experimento"]], linewidth=2,
                label=f"{f['experimento']}  ({etiqueta(f)})")
        dibujadas += 1

    if not dibujadas:
        plt.close(fig)
        return None

    ax.set_xlabel("Época")
    ax.set_ylabel("mAP50 (validación)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", color=REJILLA, linewidth=0.8)
    ax.set_title("Evolución del mAP50 durante el entrenamiento", loc="left", fontsize=16)
    ax.legend(loc="upper left", fontsize=10, labelcolor=TEXTO)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo", nargs="*", help="experimentos a incluir (en este orden)")
    args = parser.parse_args()

    filas = leer_csv(RESULTADOS / "metricas.csv")
    por_clase = leer_csv(RESULTADOS / "metricas_por_clase.csv")
    if not filas:
        raise SystemExit("No hay resultados/metricas.csv. Ejecuta antes experimentos.py")

    if args.solo:
        por_nombre = {f["experimento"]: f for f in filas}
        filas = [por_nombre[n] for n in args.solo if n in por_nombre]

    if len(filas) > len(COLORES):
        raise SystemExit(f"Máximo {len(COLORES)} experimentos por gráfica; usa --solo")

    # El color se asigna por posición en metricas.csv / --solo y se
    # mantiene igual en las tres gráficas.
    colores = {f["experimento"]: COLORES[i] for i, f in enumerate(filas)}
    por_clase = [p for p in por_clase if p["experimento"] in colores]

    SALIDA.mkdir(parents=True, exist_ok=True)
    figuras = {
        "01_metricas_test.png": grafica_metricas(filas, colores),
        "02_map50_por_clase.png": grafica_por_clase(filas, por_clase, colores),
        "03_curvas_map50.png": grafica_curvas(filas, colores),
    }
    for nombre, fig in figuras.items():
        if fig is None:
            continue
        fig.savefig(SALIDA / nombre, bbox_inches="tight")
        plt.close(fig)
        print("Guardada:", SALIDA / nombre)


if __name__ == "__main__":
    main()
