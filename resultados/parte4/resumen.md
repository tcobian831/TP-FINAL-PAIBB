# Parte 4 — Volúmenes por Simpson biplano y fracción de eyección

Código: `src/camus/simpson.py`, `src/camus/estudio.py`; guía de ejecución en `GUIA_345.md`
(§4–5). Regenerar:
`pixi run python scripts/tp345.py desarrollo` (expertos en train) y `… validar` (validación).

## Método

**Geometría de cada vista** (`simpson.geometria`), igual para máscaras expertas y automáticas:

1. Contorno externo de la cavidad, el de mayor área, en mm (espaciado de cada cuadro).
2. **Cierre mitral (base):** en el 30 % derecho del contorno se aproxima un polígono y se toma el
   tramo más largo con pendiente predominantemente vertical. Es una heurística para la orientación
   de este dataset (ápex a la izquierda, base a la derecha; Parte 1).
3. **Eje largo:** del punto medio del cierre al punto del contorno más lejano (el ápex). Longitud L.
4. **20 diámetros** perpendiculares al eje, en las posiciones (i + 0,5)·L/20: el ancho del tramo
   del contorno que cruza el eje.

Si un corte no cruza el eje dentro del contorno, el contorno es degenerado o no se encuentra el
cierre, la vista se marca como falla con el motivo ("eje fuera en corte 8", etc.) y no se inventa
un valor.

**Volumen** (método de discos de la ASE/EACVI), con los diámetros aᵢ de 2CH y bᵢ de 4CH en la
misma posición relativa:

V = π/4 · h · Σ aᵢ bᵢ  (mm³ → mL dividiendo por 1000)

**FE** = 100 · (VFD − VFS) / VFD. Se rechazan volúmenes no finitos, no positivos o VFS ≥ VFD.

**Control analítico** (`tests/test_345.py`): un cilindro elíptico de diámetros 20 y 30 mm y altura
40 mm da 18,85 mL, y duplicar la escala multiplica el volumen por 8.

## Dos convenciones para la altura h

| Convención | h | Para qué |
|---|---|---|
| **Por fase** (la del plan) | máx(L2CH, L4CH)/20 en cada fase | Sustituir una fase deja el volumen de la otra exactamente fijo: es la que permite **atribuir el error a ED o a ES** |
| **Común** (columnas `comun_`) | la mayor de las 4 longitudes del paciente / 20 | Es la convención del [notebook de CAMUS](https://huggingface.co/datasets/MedOtter/CAMUS/tree/main/source_metadata/jupyter); la altura se cancela en la FE |

## Control con las máscaras expertas en train (`control.csv`, `expertos_train.csv`)

Antes de atribuirle un error a la red, se recalculó la FE con las máscaras **expertas** de los 400
pacientes de train y se comparó con la FE publicada en CAMUS (campo `ef`):

| Convención | Pacientes válidos | Sesgo (pp) | Error absoluto medio (pp) |
|---|---:|---:|---:|
| Por fase | 397 / 400 | **+7,72** | 7,72 |
| **Común** | 397 / 400 | **−0,05** | **0,81** |

- Con altura común la FE experta recalculada coincide con la publicada (error < 1 pp): **la
  geometría, las unidades y los diámetros están bien.**
- Con altura por fase hay un sesgo sistemático de +7,7 pp. No es un error de la red: es la
  convención. Como en sístole el eje es más corto, una h propia de cada fase achica más el VFS y
  sube la FE. Por eso se informan las dos convenciones y la referencia siempre es la FE experta
  recalculada con la **misma** convención (nunca el campo `ef`).
- Fallaron 3 pacientes por cortes fuera de la cavidad (patient0124, 0170, 0183).

`patient0039_exp.png`, `patient0398_exp.png` y `patient0337_exp.png` muestran el cierre (verde),
el eje (rojo) y los 20 diámetros (amarillo) sobre los pacientes de desarrollo.

## Validación con la U-Net elegida (`validacion/`)

50 pacientes; las 4 FE (referencia, sólo ED automática, sólo ES automática, ambas) son válidas en
48. Las 2 fallas son de la geometría automática en 4CH ED (patient0294 "eje fuera en corte 1",
patient0297 "eje fuera en corte 19").

| | Por fase | Común |
|---|---:|---:|
| Error absoluto medio de FE, sólo ED automática | 4,7 pp | 4,5 pp |
| Error absoluto medio de FE, sólo ES automática | 5,4 pp | 5,5 pp |
| Error absoluto medio de FE, ambas automáticas | 6,6 pp | 6,0 pp |
| Error absoluto medio de VFD / VFS | 8,9 / 5,0 mL | — |
| Domina ED / domina ES | 20 / 28 | 23 / 25 |
| Compensación | 30 / 48 (62,5 %) | 30 / 48 |
| \|error ED\| − \|error ES\|, media [IC 95 %] | −0,7 [−2,5; 1,1] pp | −1,0 [−2,7; 0,7] pp |

En validación el error de ES es algo mayor, pero el IC de la diferencia incluye el 0: no se puede
afirmar todavía qué fase domina. Se congeló todo (modelo, umbral, geometría, convenciones) antes
de abrir test (`modelos/congelado.json`).

Las figuras `validacion/patient0200_auto.png`, `patient0206_auto.png` y `patient0230_auto.png`
muestran la geometría sobre contornos automáticos. El widget (Parte 6) recalcula estos pacientes
desde los PNG y reproduce `validacion/pacientes.csv` con diferencias < 1e-13.
