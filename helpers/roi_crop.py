#!/usr/bin/env python3
# ============================================================
# Recorta todas las imágenes a la zona donde aparecen los
# defectos (región de interés, ROI) y ajusta las etiquetas.
# El dataset original no se modifica.
#
# La ROI se calcula SOLO con las etiquetas de train (más un
# margen) y se aplica igual a train, valid y test.
#
# Uso:
#   python recortar_roi.py <dataset_origen> <dataset_destino> [margen]
#
# Ejemplo:
#   python recortar_roi.py dataset_botellas dataset_botellas_roi 0.05
# ============================================================

import sys
from collections import Counter
from pathlib import Path

import cv2
import yaml

CONJUNTOS = ("train", "valid", "test")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}


def leer_etiquetas(txt, avisos):
    cajas = []
    for linea in txt.read_text(encoding="utf-8").splitlines():
        v = linea.split()
        if not v:
            continue
        if len(v) != 5:
            avisos["lineas_no_caja"] += 1
            continue
        cajas.append((int(v[0]), *map(float, v[1:])))
    return cajas


def calcular_roi(origen, margen, avisos):
    x1 = y1 = 1.0
    x2 = y2 = 0.0
    for txt in (origen / "train" / "labels").glob("*.txt"):
        for _, xc, yc, w, h in leer_etiquetas(txt, avisos):
            x1 = min(x1, xc - w / 2)
            y1 = min(y1, yc - h / 2)
            x2 = max(x2, xc + w / 2)
            y2 = max(y2, yc + h / 2)
    if x2 <= x1 or y2 <= y1:
        sys.exit("ERROR: no hay etiquetas en train para calcular la ROI")
    return (
        max(0.0, x1 - margen),
        max(0.0, y1 - margen),
        min(1.0, x2 + margen),
        min(1.0, y2 + margen),
    )


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("Uso: python recortar_roi.py <origen> <destino> [margen]")

    origen = Path(sys.argv[1]).resolve()
    destino = Path(sys.argv[2]).resolve()
    margen = float(sys.argv[3]) if len(sys.argv) == 4 else 0.05

    if not (origen / "data.yaml").exists():
        sys.exit(f"ERROR: no existe {origen / 'data.yaml'}")
    if destino.exists():
        sys.exit(f"ERROR: {destino} ya existe. Bórralo o elige otro nombre.")

    avisos = Counter()
    rx1, ry1, rx2, ry2 = calcular_roi(origen, margen, avisos)

    print(f"ROI (normalizada): x {rx1:.3f}-{rx2:.3f}  y {ry1:.3f}-{ry2:.3f}")
    print(f"Se conserva el {100 * (rx2 - rx1) * (ry2 - ry1):.1f} % del área")

    estadisticas = Counter()
    tamanos = Counter()

    for conjunto in CONJUNTOS:
        img_src = origen / conjunto / "images"
        lbl_src = origen / conjunto / "labels"
        if not img_src.exists():
            print(f"AVISO: no existe {img_src}, se omite")
            continue

        img_dst = destino / conjunto / "images"
        lbl_dst = destino / conjunto / "labels"
        img_dst.mkdir(parents=True)
        lbl_dst.mkdir(parents=True)

        for img_path in sorted(img_src.iterdir()):
            if img_path.suffix.lower() not in EXTENSIONES:
                continue

            imagen = cv2.imread(str(img_path))
            if imagen is None:
                avisos["imagenes_ilegibles"] += 1
                continue

            H, W = imagen.shape[:2]
            X0, Y0 = int(rx1 * W), int(ry1 * H)
            X1, Y1 = int(round(rx2 * W)), int(round(ry2 * H))
            recorte = imagen[Y0:Y1, X0:X1]
            ch, cw = recorte.shape[:2]

            tamanos[(W, H, cw, ch)] += 1
            cv2.imwrite(str(img_dst / img_path.name), recorte)

            txt = lbl_src / f"{img_path.stem}.txt"
            lineas = []
            if txt.exists():
                for clase, xc, yc, w, h in leer_etiquetas(txt, avisos):
                    # Caja en píxeles de la imagen original
                    bx1 = (xc - w / 2) * W - X0
                    by1 = (yc - h / 2) * H - Y0
                    bx2 = (xc + w / 2) * W - X0
                    by2 = (yc + h / 2) * H - Y0

                    # Recortar la caja a los límites de la ROI
                    cx1, cy1 = max(0, bx1), max(0, by1)
                    cx2, cy2 = min(cw, bx2), min(ch, by2)

                    if cx2 - cx1 < 1 or cy2 - cy1 < 1:
                        estadisticas[(conjunto, "eliminadas")] += 1
                        continue
                    if (cx1, cy1, cx2, cy2) != (bx1, by1, bx2, by2):
                        estadisticas[(conjunto, "recortadas")] += 1

                    estadisticas[(conjunto, "conservadas")] += 1
                    lineas.append(
                        f"{clase} "
                        f"{(cx1 + cx2) / 2 / cw:.6f} {(cy1 + cy2) / 2 / ch:.6f} "
                        f"{(cx2 - cx1) / cw:.6f} {(cy2 - cy1) / ch:.6f}"
                    )

            contenido = "\n".join(lineas) + ("\n" if lineas else "")
            (lbl_dst / f"{img_path.stem}.txt").write_text(contenido, encoding="utf-8")

    with open(origen / "data.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    nuevo_cfg = {
        "path": str(destino),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": cfg["nc"],
        "names": cfg["names"],
    }
    with open(destino / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(nuevo_cfg, f, sort_keys=False, allow_unicode=True)

    print("\nTamaños (original -> recorte):")
    for (W, H, cw, ch), n in tamanos.most_common(5):
        print(f"  {W}x{H} -> {cw}x{ch}: {n} imágenes")

    print("\nCajas por conjunto:")
    for conjunto in CONJUNTOS:
        print(
            f"  {conjunto:5s}: "
            f"conservadas={estadisticas[(conjunto, 'conservadas')]}  "
            f"recortadas={estadisticas[(conjunto, 'recortadas')]}  "
            f"eliminadas={estadisticas[(conjunto, 'eliminadas')]}"
        )

    for clave, n in avisos.items():
        print(f"AVISO: {clave} = {n}")

    print(f"\nDataset creado en: {destino}")


if __name__ == "__main__":
    main()
