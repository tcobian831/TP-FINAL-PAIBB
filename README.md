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

## Estructura

| Ruta | Contenido |
|---|---|
| `src/camus/` | Código compartido: rutas, lectura de datos, controles |
| `scripts/` | Pasos del pipeline, numerados |
| `config/` | Hashes de los datos y pacientes de desarrollo |
| `resultados/` | CSV y figuras de cada parte |
| `tests/` | Pruebas automatizadas |
| `data/` | Datos (no versionados) |
