# Detección de defectos en envases con YOLO

Inspección visual de botellas (burbujas y puntos negros) como problema análogo a la inspección del sello en botes de comida preparada.

## Dataset

Roboflow, *Bottle Inspection* v4 (formato YOLOv11): 544 imágenes de 2046×2046, 5 clases (AirBubble, BlackSpot, GasBubble, Pockmark, Unknown).

Se coloca en `data/botellas_original`. Las variantes se generan con:

```bash
python recortar_roi.py    datos/botellas_original     data/botellas_roi_original 0.05
python remapear_clases.py datos/botellas_original     datos/botellas_remap
python remapear_clases.py datos/botellas_roi_original datos/botellas_roi_remap
```

## Entorno

### Con Nix (recomendado)
```bash
nix develop # fija el sistema Python (flake.lock), las dependencias exactas (uv.lock) y activa el .venv
```

### Sin Nix

```bash
uv sync --frozen # Crea .venv con las versiones exactas de uv.lock
source .venv/bin/activate # o anteponer `uv run` a cada comando
```

Si no está instalado Python 3.12 en el sistema, `uv` lo descarga automáticamente. En distribuciones mínimas puede hacer falta instalar `libGL` para OpenCV.

## Uso

```bash
python experimentos.py              # entrena lo que falte y evalúa todo en test
python graficas.py                  # gráficas en resultados/graficas/
python visualizar.py --exp y11_roi_1344   # qué detecta el modelo
```

Los experimentos se definen en `experimentos.yaml`.

## Estructura

```
experimentos.yaml     definición de los experimentos
experimentos.py       entrenamiento + evaluación -> resultados/metricas*.csv
graficas.py           gráficas para la presentación
visualizar.py         aciertos / fallos / falsas detecciones por imagen
recortar_roi.py       recorte de la región de interés
remapear_clases.py    fusión de clases
resultados/           CSV y gráficas (versionados)
runs/                 entrenamientos de Ultralytics (no versionados)
data/                 datasets (no versionados)
```
