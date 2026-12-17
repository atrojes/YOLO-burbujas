#!/usr/bin/env python3

# ============================================================
# Muestra qué hace un modelo sobre imágenes concretas.
#
# Para cada imagen genera un PNG con:
#   - a la izquierda, la imagen completa con las cajas;
#   - a la derecha, un zoom de cada defecto (son de pocos
#     píxeles y en la imagen completa apenas se ven).
#
# Cada caja se clasifica como:
#   ACIERTO   defecto real que el modelo ha encontrado (verde)
#   FALLO     defecto real que el modelo NO ha encontrado (rojo)
#   FALSA     detección donde no hay defecto real (naranja)
#
# Uso:
#   python visualizar.py --exp y11_5clases_roi_1344
#   python visualizar.py --exp y11_5clases_roi_1344 --n 10 --conf 0.15
#   python visualizar.py --exp y11_5clases_roi_1344 --todas
#   python visualizar.py --exp y11_5clases_roi_1344 --imagen 2_C_2_0_1_2
#
# Salida: resultados/visualizaciones/<exp>_conf<umbral>/
#   <imagen>.png          una figura por imagen
#   resumen.csv           aciertos / fallos / falsas por imagen
# ============================================================

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
RESULTADOS = BASE / "resultados"
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}

# Colores de estado (RGB) + etiqueta de texto: nunca solo color.
ESTADOS = {
    "ACIERTO": (10, 172, 35),
    "FALLO": (236, 70, 71),
    "FALSA": (244, 114, 48),
}
GT_COLOR = (255, 255, 255)


def config_experimento(nombre, ruta_config):
    with open(ruta_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    comun = cfg.get("comun", {})
    for exp in cfg["experimentos"]:
        if exp["nombre"] == nombre:
            return {
                "data": (BASE / exp["data"]).resolve(),
                "imgsz": exp.get("imgsz", comun.get("imgsz", 640)),
                "device": exp.get("device", comun.get("device", 0)),
            }
    raise SystemExit(f"No existe el experimento {nombre} en {ruta_config}")


def carpetas_split(ruta_yaml, split):
    with open(ruta_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raiz = Path(cfg.get("path", ruta_yaml.parent))
    if not raiz.is_absolute():
        raiz = (ruta_yaml.parent / raiz).resolve()
    clave = "val" if split in ("val", "valid") else split
    imagenes = (raiz / cfg[clave]).resolve()
    # Convención YOLO: .../<split>/images -> .../<split>/labels
    etiquetas = imagenes.parent / "labels"
    nombres = cfg["names"]
    if isinstance(nombres, list):
        nombres = dict(enumerate(nombres))
    return imagenes, etiquetas, {int(k): v for k, v in nombres.items()}


def leer_gt(txt, ancho, alto):
    cajas = []
    if not txt.exists():
        return cajas
    for linea in txt.read_text(encoding="utf-8").splitlines():
        v = linea.split()
        if len(v) != 5:
            continue
        c, xc, yc, w, h = int(v[0]), *map(float, v[1:])
        cajas.append((c, (xc - w / 2) * ancho, (yc - h / 2) * alto,
                      (xc + w / 2) * ancho, (yc + h / 2) * alto))
    return cajas


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def emparejar(gt, pred, umbral):
    """Empareja predicciones con defectos reales (de mayor a menor confianza).
    Un acierto exige IoU >= umbral; la clase se informa pero no se exige."""
    usados = set()
    elementos = []
    for c, conf, caja in sorted(pred, key=lambda p: -p[1]):
        mejor, mejor_iou = None, umbral
        for i, (_, *g) in enumerate(gt):
            if i in usados:
                continue
            valor = iou(caja, g)
            if valor >= mejor_iou:
                mejor, mejor_iou = i, valor
        if mejor is None:
            elementos.append(("FALSA", c, conf, caja, None))
        else:
            usados.add(mejor)
            elementos.append(("ACIERTO", c, conf, caja, gt[mejor]))
    for i, (c, *g) in enumerate(gt):
        if i not in usados:
            elementos.append(("FALLO", c, None, tuple(g), gt[i]))
    return elementos


def dibujar(imagen, caja, color, grosor, minimo):
    """Dibuja la caja, agrandada hasta un tamaño mínimo para que se vea."""
    x1, y1, x2, y2 = caja
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    mw, mh = max(x2 - x1, minimo) / 2, max(y2 - y1, minimo) / 2
    cv2.rectangle(imagen, (int(cx - mw), int(cy - mh)), (int(cx + mw), int(cy + mh)),
                  color, grosor, cv2.LINE_AA)


def zoom(imagen, elemento, nombres, ventana):
    estado, c, conf, caja, gt = elemento
    alto, ancho = imagen.shape[:2]
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    lado = max(ventana, 3 * (caja[2] - caja[0]), 3 * (caja[3] - caja[1]))
    x0 = int(min(max(0, cx - lado / 2), max(0, ancho - lado)))
    y0 = int(min(max(0, cy - lado / 2), max(0, alto - lado)))
    recorte = imagen[y0:y0 + int(lado), x0:x0 + int(lado)].copy()
    escala = 256 / max(recorte.shape[:2])
    recorte = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)

    def local(b):
        return [(b[0] - x0) * escala, (b[1] - y0) * escala, (b[2] - x0) * escala, (b[3] - y0) * escala]

    if gt is not None:
        dibujar(recorte, local(gt[1:]), GT_COLOR, 1, 0)
    if estado != "FALLO":
        dibujar(recorte, local(caja), ESTADOS[estado], 2, 0)

    if estado == "FALLO":
        texto = f"FALLO\nreal: {nombres.get(c, c)}"
    elif estado == "FALSA":
        texto = f"FALSA\n{nombres.get(c, c)} {conf:.2f}"
    else:
        real = nombres.get(gt[0], gt[0])
        pred = nombres.get(c, c)
        clase = pred if pred == real else f"{pred} (real: {real})"
        texto = f"ACIERTO\n{clase} {conf:.2f}"
    return recorte, texto


def figura(ruta, imagen, elementos, nombres, max_zoom):
    alto, ancho = imagen.shape[:2]
    grosor = max(2, round(max(alto, ancho) / 400))
    minimo = max(alto, ancho) / 40

    completa = imagen.copy()
    # Primero las falsas (más finas) para que no tapen aciertos y fallos.
    for estado, _, _, caja, gt in sorted(elementos, key=lambda e: e[0] != "FALSA"):
        g = max(1, grosor // 2) if estado == "FALSA" else grosor
        dibujar(completa, caja, ESTADOS[estado], g, minimo)

    zooms = elementos[:max_zoom]
    columnas = 4
    filas_zoom = max(1, -(-len(zooms) // columnas))

    fig = plt.figure(figsize=(16, max(7, 2.6 * filas_zoom)))
    rejilla = fig.add_gridspec(filas_zoom, columnas + 3)
    ax = fig.add_subplot(rejilla[:, :3])
    ax.imshow(completa)
    ax.axis("off")

    cuenta = {e: sum(1 for x in elementos if x[0] == e) for e in ESTADOS}
    ax.set_title(f"{ruta.name}\nACIERTOS {cuenta['ACIERTO']} · FALLOS {cuenta['FALLO']} · "
                 f"FALSAS {cuenta['FALSA']}", loc="left", fontsize=12)

    for i, elemento in enumerate(zooms):
        recorte, texto = zoom(imagen, elemento, nombres, ventana=48)
        axz = fig.add_subplot(rejilla[i // columnas, 3 + i % columnas])
        axz.imshow(recorte)
        axz.set_xticks([])
        axz.set_yticks([])
        for borde in axz.spines.values():
            borde.set_color([v / 255 for v in ESTADOS[elemento[0]]])
            borde.set_linewidth(3)
        axz.set_title(texto, fontsize=9)

    if not elementos:
        ax.text(0.5, -0.05, "Sin defectos reales ni detecciones", transform=ax.transAxes,
                ha="center", fontsize=11)

    if len(elementos) > max_zoom:
        fig.text(0.99, 0.01, f"(+{len(elementos) - max_zoom} sin zoom)", ha="right", fontsize=9)

    fig.text(0.01, 0.01, "Blanco fino en el zoom: caja real (ground truth)", fontsize=9, color="#666666")
    fig.tight_layout()
    return fig, cuenta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="nombre del experimento en experimentos.yaml")
    parser.add_argument("--config", default=str(BASE / "experimentos.yaml"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=6, help="número de imágenes")
    parser.add_argument("--todas", action="store_true", help="todas las imágenes del split")
    parser.add_argument("--imagen", nargs="+",
                        help="imágenes concretas: basta con parte del nombre (sin el hash de Roboflow)")
    parser.add_argument("--conf", type=float, default=0.25, help="umbral de confianza")
    parser.add_argument("--iou", type=float, default=0.3, help="IoU mínimo para contar acierto")
    parser.add_argument("--max-zoom", type=int, default=12)
    args = parser.parse_args()

    exp = config_experimento(args.exp, args.config)
    pesos = RUNS / args.exp / "weights" / "best.pt"
    if not pesos.exists():
        raise SystemExit(f"No existe {pesos}")

    carpeta_img, carpeta_lbl, nombres = carpetas_split(exp["data"], args.split)
    imagenes = sorted(p for p in carpeta_img.iterdir() if p.suffix.lower() in EXTENSIONES)

    # Primero las imágenes con defectos reales, luego las demás.
    def tiene_defectos(p):
        txt = carpeta_lbl / f"{p.stem}.txt"
        return txt.exists() and txt.stat().st_size > 0

    imagenes = [p for p in imagenes if tiene_defectos(p)] + \
               [p for p in imagenes if not tiene_defectos(p)]
    if args.imagen:
        elegidas = []
        for parte in args.imagen:
            coincidencias = [p for p in imagenes if parte in p.name]
            if not coincidencias:
                raise SystemExit(f"Ninguna imagen de {args.split} contiene '{parte}'")
            if len(coincidencias) > 1:
                print(f"AVISO: '{parte}' coincide con {len(coincidencias)} imágenes; se usan todas")
            elegidas += [p for p in coincidencias if p not in elegidas]
        imagenes = elegidas
    elif not args.todas:
        imagenes = imagenes[:args.n]

    # Una carpeta por umbral para poder comparar sin sobrescribir.
    salida = RESULTADOS / "visualizaciones" / f"{args.exp}_conf{args.conf:g}"
    salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(pesos))

    resumen = []
    for ruta in imagenes:
        bgr = cv2.imread(str(ruta))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        alto, ancho = rgb.shape[:2]

        r = modelo.predict(bgr, imgsz=exp["imgsz"], conf=args.conf,
                           device=exp["device"], verbose=False)[0]
        pred = [(int(c), float(p), tuple(b))
                for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        gt = leer_gt(carpeta_lbl / f"{ruta.stem}.txt", ancho, alto)

        elementos = emparejar(gt, pred, args.iou)
        orden = {"FALLO": 0, "ACIERTO": 1, "FALSA": 2}
        elementos.sort(key=lambda e: orden[e[0]])

        fig, cuenta = figura(ruta, rgb, elementos, nombres, args.max_zoom)
        fig.savefig(salida / f"{ruta.stem}.png", dpi=130, facecolor="white", bbox_inches="tight")
        plt.close(fig)

        resumen.append({"imagen": ruta.name, "defectos_reales": len(gt),
                        "detecciones": len(pred), "aciertos": cuenta["ACIERTO"],
                        "fallos": cuenta["FALLO"], "falsas": cuenta["FALSA"]})
        print(f"{ruta.name}: reales={len(gt)} aciertos={cuenta['ACIERTO']} "
              f"fallos={cuenta['FALLO']} falsas={cuenta['FALSA']}")

    if resumen:
        with open(salida / "resumen.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(resumen[0].keys()))
            w.writeheader()
            w.writerows(resumen)

        total = {k: sum(r[k] for r in resumen) for k in ("defectos_reales", "aciertos", "fallos", "falsas")}
        print(f"\nTOTAL ({len(resumen)} imágenes, conf={args.conf}): "
              f"reales={total['defectos_reales']} aciertos={total['aciertos']} "
              f"fallos={total['fallos']} falsas={total['falsas']}")
        print("Guardado en:", salida)


if __name__ == "__main__":
    main()
