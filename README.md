# Fracción de eyección en CAMUS: efecto de la segmentación automática por fase

**Autores:** Victoria Sol Álvarez Taboada y Tomás Cobián
**Asignatura:** 16.85 — Procesamiento Avanzado de Imágenes en Biología y Biomedicina, 2.º cuatrimestre de 2026
**Profesor:** Roberto Sebastián Tomás

## Objetivo

Medir cuánto cambia la fracción de eyección (FE) cuando los contornos de la cavidad del
ventrículo izquierdo salen de una U-Net en lugar del experto: sólo en diástole (ED), sólo en
sístole (ES) o en ambas fases, y con qué frecuencia los errores de las dos fases se compensan.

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

Los datos no se versionan. Los tres Parquet (≈186 MB) van en `data/parquet/` con sus nombres
originales (`train-00000-of-00001.parquet`, `validation-…`, `test-…`). Para usar otra carpeta,
definir la variable de entorno `CAMUS_DATOS` (ver `src/camus/rutas.py`).
`config/parquet_sha256.json` guarda el SHA-256 de cada archivo y la exportación lo verifica.

## Instalación

Requiere [pixi](https://pixi.sh). Python 3.10 y napari 0.5, fijados en `pixi.toml` / `pixi.lock`.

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

- **Exportación** (`scripts/01_exportar.py`): misma lógica y nombres que `ver_camus.py`
  (`{paciente}_{vista}_{fase}.png`), pero el CSV de metadatos conserva además la calidad de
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
En corto: el ruido es **speckle** (dependiente de la señal y espacialmente correlacionado, grano
de ~2 × 3,6 px), así que se mide en ROIs homogéneas definidas por la máscara experta; la calidad
Good / Medium / Poor de CAMUS se refleja en el contraste del borde endocárdico; los filtros de
speckle mejoran la separabilidad cavidad-miocardio y **CLAHE sola la empeora**.

## Parte 2 · Preprocesamiento de entrada de la U-Net

```powershell
pixi run control-preproceso  # ida y vuelta en 2000 máscaras y figura antes/después -> resultados/parte2/
pixi run preparar-entradas   # entradas pre-calculadas -> data/entradas/{base,nlm_clahe}/{particion}.npz
```

Decisiones y controles en [`resultados/parte2/resumen.md`](resultados/parte2/resumen.md).
`src/camus/preproceso.py` no depende de torch y se usa igual en Colab, en la evaluación y en
napari; los parámetros están en `config/preproceso.json`. Se entrenan dos configuraciones:

| Configuración | Pasos sobre el cuadro redimensionado (lado mayor 256 px, bilineal) |
|---|---|
| `base` | intensidad / 255 |
| `nlm_clahe` | NLM (σ fijo = 16,31, h = 0,8·σ, parche 5, distancia 6) → CLAHE (clipLimit 2, grilla 8 × 8) → / 255 |

En ambas, relleno negro centrado hasta 256 × 256 y el fondo fuera del sector se mantiene en 0.
La inversa quita el relleno, reescala las **probabilidades** (bilineal) a la grilla original y
recién ahí se aplica el umbral.

```python
from camus import preproceso, entradas
e = preproceso.preparar(imagen, mascara, "nlm_clahe")  # o "base"
x, y, t = e["x"], e["y"], e["transformacion"]           # (256,256) float32, (256,256) uint8, dict
prob = preproceso.restaurar_probabilidad(prob_256, t)   # grilla original, antes del umbral

d = entradas.cargar("nlm_clahe", "train")               # todo pre-calculado (se regenera si cambió la config)
```


Todas las corridas agregan filas a `resultados/registro_experimentos.csv` (CSV acumulativo, una
fila por experimento × conjunto × métrica, con un `experimento_id` que es un hash de la
configuración y el commit del código).

## Estructura

| Ruta | Contenido |
|---|---|
| `src/camus/` | Código compartido: `rutas`, `datos`, `verificacion`, `calidad` (ruido y speckle), `preproceso`, `entradas` (caché de entradas de la red), `registro` (CSV acumulativo) |
| `scripts/` | Pasos del pipeline, numerados |
| `config/` | Hashes de los datos, pacientes de desarrollo y parámetros de preprocesamiento |
| `resultados/` | CSV y figuras de cada parte |
| `tests/` | Pruebas automatizadas |
| `data/` | Datos (no versionados) |
