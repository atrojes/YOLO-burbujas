#!/usr/bin/env python3
# ============================================================
# Crea una COPIA del dataset con las clases fusionadas.
# El dataset original no se modifica.
#
# Uso:
#   python remapear_clases.py <dataset_origen> <dataset_destino>
#
# Ejemplo:
#   python remapear_clases.py dataset_botellas dataset_defecto
# ============================================================

import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

# Por defecto: las 5 clases pasan a una sola, "defecto".
MAPA = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
NOMBRES_NUEVOS = ["defecto"]

CONJUNTOS = ("train", "valid", "test")


def main():
    if len(sys.argv) != 3:
        sys.exit("Uso: python remapear_clases.py <dataset_origen> <dataset_destino>")

    origen = Path(sys.argv[1]).resolve()
    destino = Path(sys.argv[2]).resolve()

    if not (origen / "data.yaml").exists():
        sys.exit(f"ERROR: no existe {origen / 'data.yaml'}")
    if destino.exists():
        sys.exit(f"ERROR: {destino} ya existe. Bórralo o elige otro nombre.")

    with open(origen / "data.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    nombres = cfg["names"]
    if isinstance(nombres, dict):
        nombres = [nombres[k] for k in sorted(nombres, key=int)]

    print("Mapeo de clases:")
    for i, nombre in enumerate(nombres):
        if i not in MAPA:
            sys.exit(f"ERROR: la clase {i} ({nombre}) no está en MAPA")
        print(f"  {i} {nombre:12s} -> {MAPA[i]} {NOMBRES_NUEVOS[MAPA[i]]}")

    cajas = Counter()
    imagenes = Counter()

    for conjunto in CONJUNTOS:
        img_src = origen / conjunto / "images"
        lbl_src = origen / conjunto / "labels"

        if not img_src.exists():
            print(f"AVISO: no existe {img_src}, se omite")
            continue

        shutil.copytree(img_src, destino / conjunto / "images")
        lbl_dst = destino / conjunto / "labels"
        lbl_dst.mkdir(parents=True)

        imagenes[conjunto] = sum(1 for _ in img_src.iterdir())

        if not lbl_src.exists():
            continue

        for txt in lbl_src.glob("*.txt"):
            lineas = []
            for linea in txt.read_text(encoding="utf-8").splitlines():
                valores = linea.split()
                if not valores:
                    continue
                nueva = MAPA[int(valores[0])]
                # Se conservan las coordenadas tal cual
                lineas.append(" ".join([str(nueva), *valores[1:]]))
                cajas[(conjunto, nueva)] += 1

            contenido = "\n".join(lineas) + ("\n" if lineas else "")
            (lbl_dst / txt.name).write_text(contenido, encoding="utf-8")

    nuevo_cfg = {
        "path": str(destino),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(NOMBRES_NUEVOS),
        "names": NOMBRES_NUEVOS,
    }

    with open(destino / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(nuevo_cfg, f, sort_keys=False, allow_unicode=True)

    print("\nResultado:")
    for conjunto in CONJUNTOS:
        resumen = ", ".join(
            f"{NOMBRES_NUEVOS[c]}={cajas[(conjunto, c)]}"
            for c in range(len(NOMBRES_NUEVOS))
        )
        print(f"  {conjunto:5s}: {imagenes[conjunto]} imágenes | cajas: {resumen}")

    print(f"\nDataset creado en: {destino}")
    print(f"YAML: {destino / 'data.yaml'}")


if __name__ == "__main__":
    main()
