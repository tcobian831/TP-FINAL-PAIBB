# Estimación de la fracción de eyección en ecocardiografía 2D: efecto de los errores de segmentación en diástole y sístole

**Autores:** Victoria Sol Álvarez Taboada y Tomás Cobián

**Asignatura:** 16.85 — Procesamiento Avanzado de Imágenes en Biología y Biomedicina, 2.º cuatrimestre de 2026

**Profesor:** Roberto Sebastián Tomás

## Objetivo

Cuantificar el efecto de los errores de segmentación de la cavidad ventricular izquierda
sobre la estimación de la fracción de eyección (FE). Los contornos expertos se sustituyen
por los obtenidos mediante una U-Net al final de la diástole (ED), al final de la sístole (ES)
o en ambas fases. El análisis determina qué fase contribuye más al error de FE y con qué
frecuencia se compensan los errores de ambas fases.

## Inicio rápido (Windows, PowerShell)

Requiere [pixi](https://pixi.sh/latest/installation/) y [Git](https://git-scm.com/download/win). No
hace falta instalar Python ni CUDA, y no hace falta entrenar: los pesos de las dos U-Net están en
`modelos/`.

```powershell
git clone https://github.com/tcobian831/TP-FINAL-PAIBB.git
cd TP-FINAL-PAIBB
$env:PYTHONUTF8 = '1'
pixi install            # entorno fijado en pixi.lock (~1 min con caché)
pixi run descargar      # 3 Parquet de CAMUS ed_es desde Hugging Face (~186 MB), con verificación SHA-256
pixi run exportar       # PNG + metadatos en data/CAMUS_PNG
pixi run widget         # abre napari con el widget del TP
```

`pixi run test` corre las 47 pruebas (≈1,5 min). Se probó así desde un clon limpio del repositorio.

## Datos

CAMUS ed_es: 2000 cuadros ecocardiográficos 2D de 500 pacientes (vistas apicales 2CH y 4CH, en
ED y ES), con máscara experta (0 fondo, 1 cavidad VI, 2 miocardio VI, 3 aurícula izquierda) y
espaciado 0,308 × 0,308 mm. Licencia CC BY-NC-SA 4.0.

> Leclerc S. et al. *Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D
> Echocardiography*. IEEE Transactions on Medical Imaging, 38(9):2198–2210, 2019.

| Partición | Pacientes | Cuadros |
|---|---:|---:|
| train | 400 | 1600 |
| validation | 50 | 200 |
| test | 50 | 200 |

Fuente: [MedOtter/CAMUS en Hugging Face](https://huggingface.co/datasets/MedOtter/CAMUS), carpeta
[`ed_es`](https://huggingface.co/datasets/MedOtter/CAMUS/tree/main/ed_es) (conversión de la reedición
pública de CAMUS). Modalidad: ecocardiografía 2D modo B, escala de grises de 8 bits, tamaño
variable (292–973 × 323–1181 px).

Los datos no se versionan. `pixi run descargar` baja los tres Parquet (≈186 MB) a `data/parquet/`
con sus nombres originales (`train-00000-of-00001.parquet`, `validation-…`, `test-…`); también se
pueden bajar a mano desde el enlace de arriba y copiarlos ahí. Para usar otra carpeta,
definir la variable de entorno `CAMUS_DATOS` (ver `src/camus/rutas.py`).
`config/parquet_sha256.json` guarda el SHA-256 de cada archivo y la exportación lo verifica.

## Instalación

Requiere [pixi](https://pixi.sh). Entorno fijado en `pixi.toml` / `pixi.lock`; versiones usadas:
**Python 3.10.22, napari 0.5.6**, PySide6 6.10.2, PyTorch 2.10.0 (CPU), NumPy 2.2.6,
scikit-image 0.25.2, OpenCV 4.13.0 (pixi 0.76.1, Windows 11). El entrenamiento de la U-Net se hizo
en Colab (Python 3.13, PyTorch 2.14, GPU T4); ver `GUIA_345.md` y `modelos/*.json`.

```powershell
pixi install
```

En Windows, si al importar `cv2` aparece un `UnicodeDecodeError` de `cp1252`, ejecutar
`$env:PYTHONUTF8 = '1'` antes de las tareas de pixi.

## Parte 1 · Preparación y verificación de los datos

```powershell
pixi run exportar      # Parquet -> data/CAMUS_PNG (PNG + metadatos_{particion}.csv)
pixi run verificar     # controles de integridad -> resultados/parte1/verificacion.csv
pixi run describir     # tabla y figuras del dataset, pacientes de desarrollo
pixi run ver-paciente  # abre en napari los pacientes de desarrollo
pixi run test          # pruebas automatizadas
```

- **Exportación** (`scripts/01_exportar.py`): archivos `{paciente}_{vista}_{fase}.png`.
  El CSV de metadatos conserva la calidad de
  imagen por vista (`image_quality`), sexo, edad, frecuencia de cuadro e índices ED/ES.
- **Verificación** (`scripts/02_verificar.py`, `src/camus/verificacion.py`): 4 cuadros por
  paciente, cada paciente en una sola partición, imagen y máscara del mismo tamaño, etiquetas
  en {0,1,2,3}, cavidad no vacía, espaciado positivo y metadatos coherentes por paciente.
  Además informa cavidades en más de un componente, vistas con área ED ≤ ES y las fases que el
  propio dataset marca como poco confiables o con la secuencia invertida.
- **Descripción** (`scripts/03_describir.py`): `resultados/parte1/resumen_particiones.csv`,
  distribución de FE y de tamaños por partición y los cuatro cuadros de tres pacientes de
  desarrollo (uno por nivel de calidad) en `config/pacientes_desarrollo.json`.

Resultados y hallazgos en [`resultados/parte1/resumen.md`](resultados/parte1/resumen.md).

## Parte 1.5 · Diagnóstico de ruido, speckle y calidad

```powershell
pixi run diagnostico-ruido   # 2000 cuadros (~5 min) -> resultados/parte1_5/
pixi run comparar-filtros    # filtros y realce a 256 px en 200 cuadros de train (~1 min) -> resultados/parte2/
```

Decisiones, números y figuras en [`resultados/parte1_5/resumen.md`](resultados/parte1_5/resumen.md).
El ruido presenta un patrón de **speckle** (dependiente de la señal y espacialmente correlacionado, grano
de ~2 × 3,6 px), así que se mide en ROIs homogéneas definidas por la máscara experta; la calidad
Good / Medium / Poor de CAMUS se refleja en el contraste del borde endocárdico; los filtros de
speckle mejoran la separabilidad cavidad-miocardio y **CLAHE sola la empeora**.

## Parte 2 · Preprocesamiento de entrada de la U-Net

```powershell
pixi run control-preproceso  # ida y vuelta en 2000 máscaras y figura antes/después -> resultados/parte2/
pixi run preparar-entradas   # entradas precalculadas -> data/entradas/{base,nlm_clahe}/{particion}.npz
```

Decisiones y controles en [`resultados/parte2/resumen.md`](resultados/parte2/resumen.md).
`src/camus/preproceso.py` no depende de torch y se usa igual en Colab, en la evaluación y en
napari; los parámetros están en `config/preproceso.json`. Se entrenan dos configuraciones:

| Configuración | Pasos sobre el cuadro redimensionado (lado mayor 256 px, bilineal) |
|---|---|
| `base` | intensidad / 255 |
| `nlm_clahe` | NLM (σ fijo = 16,31, h = 0,8·σ, parche 5, distancia 6) → CLAHE (clipLimit 2, grilla 8 × 8) → / 255 |

En ambas se aplica relleno negro centrado hasta 256 × 256 y se mantiene en cero el fondo fuera del sector.
La inversa quita el relleno, reescala las **probabilidades** (bilineal) a la grilla original y
a continuación se aplica el umbral.

```python
# Ejemplo de uso desde la raíz, con imagen, mascara y prob_256 ya disponibles
import sys
sys.path.insert(0, "src")
from camus import preproceso, entradas
e = preproceso.preparar(imagen, mascara, "nlm_clahe")  # o "base"
x, y, t = e["x"], e["y"], e["transformacion"]           # (256,256) float32, (256,256) uint8, dict
prob = preproceso.restaurar_probabilidad(prob_256, t)   # grilla original, antes del umbral

d = entradas.cargar("nlm_clahe", "train")               # todo precalculado (se regenera si cambió la config)
```


Todas las corridas agregan filas a `resultados/registro_experimentos.csv` (CSV acumulativo, una
fila por experimento × conjunto × métrica, con un `experimento_id` que es un hash de la
configuración y el commit del código).

## Partes 3 a 5 · Segmentación, volumetría y evaluación en prueba

El [protocolo de reproducción](GUIA_345.md) detalla el entrenamiento en Colab y la evaluación local.
La ejecución del widget utiliza los pesos incluidos en `modelos/` y no requiere repetir el entrenamiento.

### Parte 3 · Segmentación con U-Net

Se entrenaron dos variantes de una U-Net de cuatro niveles (16–128 canales, 482 449 parámetros),
cada una compartida entre vistas y fases. La función de pérdida fue **½ BCE con logits + ½ (1 − Dice suave)**.
El Dice medio de validación fue de 0,927 con `base` y de 0,920 con `nlm_clahe`.
Se seleccionó `base` con umbral 0,50 y sin posprocesamiento. [Resultados de segmentación](resultados/parte3/resumen.md).

### Parte 4 · Método de Simpson biplano

El volumen ventricular se estima mediante 20 discos elípticos a partir de las vistas 2CH y 4CH.
En 397 de los 400 pacientes de entrenamiento se comparó la FE calculada con contornos expertos
con la FE publicada en CAMUS. Las diferencias se expresan en puntos porcentuales (pp).

| Altura de los discos | Error absoluto medio de FE | Sesgo |
|---|---:|---:|
| Por fase | 7,72 pp | +7,72 pp |
| Común a ambas fases | 0,81 pp | −0,05 pp |

La altura por fase permite sustituir los contornos de una fase sin alterar el volumen de la otra.
La altura común reproduce mejor la FE publicada. En cada análisis se recalcula la referencia
experta con la misma convención que la estimación automática. [Control geométrico](resultados/parte4/resumen.md).

### Parte 5 · Análisis del error por fase

Con el modelo y los parámetros previamente fijados, el Dice medio de prueba fue de **0,921**
en 200 cuadros de 50 pacientes. En 44 pacientes se obtuvieron las cuatro estimaciones válidas de FE,
incluida la referencia experta. Con altura por fase se obtuvieron los siguientes resultados.

| Fase automatizada | Error absoluto medio de FE |
|---|---:|
| Solo ED | 3,0 pp |
| Solo ES | 6,5 pp |
| Ambas | 6,2 pp |

El error absoluto medio fue mayor al automatizar solo la sístole. La diferencia pareada media
(ED − ES) fue de −3,5 pp (IC del 95 % de −5,6 a −1,6 pp).

En **31 de 44 pacientes (70,5 %)** los errores aislados tuvieron signos opuestos y el error
absoluto conjunto fue menor que el mayor de los dos errores absolutos aislados. En **12 de 44
(27,3 %)** fue menor que ambos. [Resultados de prueba](resultados/parte5/resumen.md) ·
[Datos por paciente](resultados/parte5/pacientes.csv).

## Cruce calidad de imagen ↔ segmentación y FE

```powershell
pixi run cruce-calidad   # ~4 min -> resultados/parte5_calidad/
```

Cruza las medidas de la Parte 1.5 con el Dice y el error de FE de las Partes 3 a 5, con IC 95 %
por bootstrap de pacientes. El contraste del borde endocárdico se correlaciona con el Dice
(ρ = 0,31 en test, 0,32 en validación) y con el **error absoluto de FE** por paciente (ρ = −0,48); NLM + CLAHE
no ayuda en las imágenes de peor calidad. Detalle en
[`resultados/parte5_calidad/resumen.md`](resultados/parte5_calidad/resumen.md).

## Parte 6 · Widget de Napari

```powershell
pixi run widget
```

Requiere los datos exportados (`pixi run exportar`) y los pesos `modelos/base.pt` y
`modelos/nlm_clahe.pt`, que están en el repositorio. La U-Net corre en CPU (~0,4 s por paciente).
Resumen, verificación y recorrido para la demo en
[`resultados/parte6/resumen.md`](resultados/parte6/resumen.md); diseño previo en
[`resultados/parte6/diseno_widget.md`](resultados/parte6/diseno_widget.md).

Un visor con los 4 cuadros del paciente en una grilla 2 × 2 (filas 2CH / 4CH, columnas ED / ES) en
mm, un panel de 5 solapas que sigue las etapas del trabajo y un informe de texto debajo:

| Solapa | Qué hace |
|---|---|
| Datos | elegir partición y paciente (con accesos a los pacientes de desarrollo y a los casos de la demo) y cargar los 4 cuadros con la máscara experta |
| Preproceso | diagnóstico de ruido del cuadro (sector, ROIs, medidas frente a la mediana de train + validation) y entrada de la red `base` / `nlm_clahe` / `clahe` |
| Segmentar | U-Net `base` (elegida) o `nlm_clahe`: probabilidad, cavidad automática, mapa de errores y Dice por cuadro |
| Simpson y FE | origen de los contornos en ED y en ES (experto / U-Net), altura por fase o común; eje, cierre mitral y 20 cortes; VFD, VFS y FE frente a la referencia, con el motivo si un cálculo falla |
| Resultados | comparar con `parte4/validacion/pacientes.csv` o `parte5/pacientes.csv`, guardar la medición en el CSV acumulativo y capturas |

Cambiar los selectores de origen no vuelve a correr la red. El widget no reimplementa cálculos:
llama a `estudio`, `preproceso`, `calidad`, `red` y `simpson`, y `tests/test_widget.py` comprueba que
reproduce los CSV de validación.

## Estructura

| Ruta | Contenido |
|---|---|
| `src/camus/` | Código compartido: `rutas`, `datos`, `verificacion`, `calidad` (ruido y speckle), `preproceso`, `entradas` (caché de entradas de la red), `registro` (CSV acumulativo) |
| `src/camus/red.py` | Arquitectura de la U-Net, pérdida e inferencia |
| `src/camus/simpson.py` | Geometría ventricular y cálculo de volúmenes |
| `src/camus/estudio.py` | Evaluación por paciente, combinaciones de contornos y cálculo de FE |
| `src/camus/ui/` | Widget de Napari: `sesion` (lógica, sin interfaz), `capas`, `ventana` |
| `widget_tp_final.py` | Lanzador del widget (`pixi run widget`) |
| `modelos/` | Pesos de las dos U-Net y su configuración (`elegido.json` = base) |
| `scripts/` | Preparación de datos, entrenamiento y evaluación |
| `config/` | Hashes de los datos, pacientes de desarrollo y parámetros de preprocesamiento |
| `resultados/` | CSV y figuras de cada parte |
| `tests/` | Pruebas automatizadas |
| `data/` | Datos (no versionados) |
