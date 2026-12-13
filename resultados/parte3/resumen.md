# Parte 3 — Segmentación de la cavidad con U-Net

Código: `src/camus/red.py`, `scripts/tp345.py`, `notebooks/CAMUS_345.ipynb`; guía de ejecución
en `GUIA_345.md`. Regenerar la selección: `pixi run python scripts/tp345.py validar` (requiere los
pesos de `modelos/`). El entrenamiento se repite en Colab con el notebook (GUIA_345 §3).

## Red

Adaptación de la U-Net del TP3 (`src/tp3/dl/unet.py`) a un canal de entrada y un logit por píxel:

| | |
|---|---|
| Arquitectura | U-Net de 4 niveles, 16 / 32 / 64 / 128 canales, convoluciones 3 × 3 + BatchNorm + ReLU, conexiones de salto |
| Parámetros | 482 449 |
| Entrada | imagen completa de 256 × 256 (preprocesamiento de la Parte 2, sin parches) |
| Salida | 1 logit por píxel → sigmoide → probabilidad de cavidad |
| Una sola red | compartida por las dos vistas (2CH, 4CH) y las dos fases (ED, ES) |

## Entrenamiento

Igual para las dos variantes, para que la única diferencia sea el preprocesamiento:

| | |
|---|---|
| Datos | 1600 cuadros de train; selección con los 200 de validación; test no se usa |
| Pérdida | ½ BCE con logits + ½ (1 − Dice suave) |
| Optimizador | Adam, lr 0,001, lotes de 8, 30 épocas, semilla 42, mismo orden de lotes |
| Aumentos | ninguno (para aislar el efecto del preprocesamiento) |
| Época elegida | la de mayor Dice medio en validación, **medido en la grilla original** (probabilidades restauradas antes del umbral 0,5) |
| Hardware | Colab, GPU Tesla T4, Python 3.13, PyTorch 2.14; la inferencia del widget corre en CPU |

**Piloto** (`piloto.png`): antes de entrenar se comprobó que la red puede memorizar 8 cuadros
(Dice ≥ 0,90 en menos de 150 pasos). Es un control de que el pipeline (datos, pérdida, gradientes)
funciona, no un resultado.

## Curvas (`base.png`, `nlm_clahe.png`, `base.csv`, `nlm_clahe.csv`)

| Variante | Mejor época | Dice validación en esa época | Época de mínima pérdida de validación |
|---|---:|---:|---:|
| **base** | **18** | **0,927** | 18 |
| nlm_clahe | 26 | 0,920 | 15 |

Las pérdidas de train y validación bajan juntas hasta la época ~8 y después la de validación se
estabiliza (~0,06) mientras la de train sigue bajando: el sobreajuste es leve. El Dice de
validación oscila entre épocas (0,88–0,93), por eso se conserva el mejor checkpoint y no el último.

## Selección del modelo, umbral y posprocesamiento (`comparacion.csv`, `barrido_cuadros.csv`)

Para cada variante se probaron umbrales 0,40 / 0,50 / 0,60, con y sin quedarse con el componente
conexo mayor: 12 alternativas, evaluadas en las 200 imágenes de validación en la grilla original.

| Variante | Umbral | Componente mayor | Dice validación |
|---|---:|:---:|---:|
| base | 0,50 | no | **0,9272** |
| base | 0,60 | no | 0,9275 |
| base | 0,40 | no | 0,9266 |
| base | 0,50 | sí | 0,9267 |
| nlm_clahe | 0,40 | sí | 0,9223 |
| nlm_clahe | 0,50 | sí | 0,9219 |
| nlm_clahe | 0,50 | no | 0,9198 |

Regla fijada de antemano: entre las alternativas a menos de 0,001 del mejor Dice se prefiere la
más simple (base, sin limpieza, umbral 0,50). **Modelo elegido: base, época 18, umbral 0,50, sin
posprocesamiento** (`modelos/elegido.json`). Las diferencias entre umbrales son menores a 0,001:
el resultado no depende de ese ajuste.

**NLM + CLAHE no mejoró la segmentación** (0,920 frente a 0,927) aunque mejoraba la separabilidad
de la imagen en la Parte 2. Por calidad, ayuda levemente en los cuadros Good y empeora los Medium y
Poor (`parte5_calidad/resumen.md`, sección C).

## Dice de validación del modelo elegido (`parte4/validacion/`)

| | Dice medio |
|---|---:|
| 2CH ED / 2CH ES | 0,937 / 0,909 |
| 4CH ED / 4CH ES | 0,939 / 0,924 |
| Good / Medium / Poor | 0,934 / 0,925 / 0,906 |

ES se segmenta peor que ED en las dos vistas: la cavidad sistólica es más chica, así que el mismo
error de borde pesa más en el Dice.

## Reproducibilidad

- Los pesos `modelos/base.pt` y `modelos/nlm_clahe.pt` están en el repositorio. Su SHA-256 y la
  huella del preprocesamiento se verifican al cargarlos (`estudio.cargar`); si no coinciden, no se
  cargan.
- `versiones.txt` registra el entorno de Colab. La evaluación en CPU (Windows, PyTorch 2.10)
  reproduce el Dice de validación de la caché con diferencias < 1e-6.
