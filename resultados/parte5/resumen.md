# Parte 5 — Experimento en test: ¿de qué fase viene el error de FE?

Código: `scripts/tp345.py`, `src/camus/estudio.py`; guía de ejecución en `GUIA_345.md` (§6).
El test se evaluó **una sola vez**, con todo congelado
(`modelos/congelado.json`: código, modelo, umbral, geometría y convenciones). Comando:
`pixi run python scripts/tp345.py test`, que no se vuelve a correr.

## Diseño

Para cada paciente de test se calculan cuatro FE, que difieren sólo en el origen de los contornos
de cada fase (las dos vistas de una fase salen siempre del mismo origen):

| FE | Contornos en ED | Contornos en ES |
|---|---|---|
| Referencia | experto | experto |
| Sólo ED automática | U-Net | experto |
| Sólo ES automática | experto | U-Net |
| Ambas automáticas | U-Net | U-Net |

- **Error** = FE estimada − FE de referencia, en puntos porcentuales (pp). La referencia es la FE
  experta recalculada con el mismo método, no la publicada.
- **Fase que domina:** la de mayor |error| aislado (comparando sólo ED con sólo ES).
- **Compensación:** los dos errores aislados tienen signos opuestos y el |error| con ambas fases
  automáticas es menor que el mayor de los dos aislados.
- **Diferencia pareada** |error ED| − |error ES| por paciente, con IC 95 % por bootstrap
  (10 000 remuestreos de pacientes). Si el IC incluye el 0, no se afirma predominio.
- Todo se informa en los **44 pacientes con las cuatro FE válidas** (de 50), en las dos
  convenciones de altura de la Parte 4.

## Segmentación en test (`cuadros.csv`, `dice_vista_fase.csv`, `dice_calidad.csv`)

Dice de la cavidad (modelo base, grilla original): **0,921 ± 0,040** (mediana 0,930; mínimo 0,754).

| | ED | ES |
|---|---:|---:|
| 2CH | 0,924 | 0,900 |
| 4CH | 0,943 | 0,916 |

Por calidad CAMUS: Good 0,933 · Medium 0,917 · Poor 0,892. Es similar a validación (0,927), así que
no hay señales de sobreajuste a la selección.

## Fallas (`pacientes.csv`, columnas `estado_*`)

| Paciente | Qué falló |
|---|---|
| patient0047 | 4CH ES automática: eje fuera en corte 8 |
| patient0194 | **referencia experta** 2CH (cortes 7 y 8): sin referencia, no se puede evaluar |
| patient0223 | 2CH ED automática: eje fuera en corte 19 |
| patient0234 | 2CH ES automática: eje fuera en corte 20 |
| patient0248 | 2CH ES automática: eje fuera en corte 19 |
| patient0266 | sólo ES automática da VFS ≥ VFD (FE no válida) |

Las fallas automáticas son sobre todo cerca del ápex (cortes 19–20; los cortes se cuentan desde la
base) y vienen de la heurística geométrica más que de la red: en 3 de los 4 cuadros el Dice es
normal (0,90–0,95). Sólo patient0248 2CH ES tiene una segmentación mala (0,78). Una de las fallas
es de la propia referencia experta. Son una limitación del Simpson automático, no de la U-Net.

## Resultado principal (`resumen.json`, `comun_resumen.json`, `errores.png`)

| 44 pacientes | Por fase: sesgo / error abs. medio | Común: sesgo / error abs. medio |
|---|---|---|
| FE, sólo ED automática | +0,1 / **3,0 pp** | +0,9 / 3,0 pp |
| FE, sólo ES automática | −5,5 / **6,5 pp** | −6,0 / 7,4 pp |
| FE, ambas automáticas | −5,2 / **6,2 pp** | −4,8 / 6,2 pp |
| VFD (sólo ED automática) | +0,4 / 6,4 mL | — |
| VFS (sólo ES automática) | +4,6 / 5,9 mL | — |

| | Por fase | Común |
|---|---:|---:|
| Domina ED / domina ES | 16 / **28** | 11 / **33** |
| \|error ED\| − \|error ES\|, media [IC 95 %] | **−3,5 [−5,6; −1,6] pp** | **−4,5 [−6,3; −2,7] pp** |
| Compensación | **31 / 44 (70 %)** | 32 / 44 (73 %) |

**Lectura:**

1. **El error de FE viene sobre todo de la sístole.** Sustituir sólo ES produce el doble de error
   que sustituir sólo ED (6,5 contra 3,0 pp), ES domina en 28 de 44 pacientes y el IC de la
   diferencia excluye el 0 en las dos convenciones. Coincide con que ES es la fase peor segmentada
   (Dice 0,900–0,916 frente a 0,924–0,943).
2. **El error es sesgado:** la red sobreestima el VFS (+4,6 mL), lo que **subestima la FE**
   (−5,5 pp). En ED el error es simétrico y no sesga la FE.
3. **La compensación es frecuente (70 %), pero chica:** con ambas fases automáticas el error
   (6,2 pp) es apenas menor que con sólo ES (6,5 pp). Una interpretación: cuando la red agranda la
   cavidad en las dos fases, el efecto sobre la FE tiene signo opuesto en ED y en ES y se cancela
   en parte, porque la FE es un cociente. Pero el sesgo sistólico es mayor y no se compensa del
   todo.
4. **Validación y test difieren en la fuerza del efecto:** en validación ES también tuvo más error,
   pero el IC incluía el 0 (Parte 4). Con una sola partición y una semilla, el resultado de test se
   presenta como hallazgo de este conjunto, no como generalización.

Casos para la demo: **patient0231**, efecto claro de la sístole (sólo ED automática +4,1 pp, sólo ES
automática −23,5 pp: el VFS pasa de 45,8 a 69,3 mL), y **patient0246**, compensación casi completa
(sólo ED +5,3 pp, sólo ES −6,6 pp, ambas −0,5 pp). El mayor efecto por fase es el de patient0217
(sólo ES −31,1 pp), pero CAMUS marca su vista 2CH con fase poco confiable, así que no se usa como
ejemplo.

## Comparación con el estado del arte (`comparacion.md`)

Leclerc et al. (IEEE TMI 2019), con U-Net sobre CAMUS, informaron un error absoluto medio de
**5,6 pp en la FE** y **9,5 mL** en volúmenes. Acá: **6,2 pp** y 6,1 mL (promedio de VFD y VFS), del
mismo orden. No es una comparación directa:

- Ellos usaron validación cruzada sobre los 500 pacientes; acá hay una partición fija con 50 de test.
- Ellos segmentaron varias estructuras con su propia geometría; acá la segmentación es binaria y el
  Simpson es propio, con dos convenciones de altura.
- La referencia acá es la FE experta recalculada con el mismo método, no la publicada.

El aporte del TP no es mejorar ese número, sino **el análisis pareado que sustituye una fase por
vez** y cuantifica cuánto pesa cada fase y cuánto se compensan.

## Archivos

| Archivo | Contenido |
|---|---|
| `cuadros.csv` | 200 cuadros: Dice, longitudes, estado de la geometría y medidas de ruido de la Parte 1.5 |
| `pacientes.csv` | 50 pacientes: volúmenes, las 4 FE en las dos convenciones, errores, estados, domina, compensa |
| `resumen.json`, `comun_resumen.json` | las tablas de arriba |
| `errores.png`, `comun_errores.png` | error sólo ED vs sólo ES por paciente; color = error con ambas, rombo = compensación |
| `dice_vista_fase.csv`, `dice_calidad.csv` | Dice por vista, fase y calidad |
| `comparacion.md` | comparación con Leclerc et al. |
