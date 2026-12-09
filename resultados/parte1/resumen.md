# Parte 1 — Preparación y verificación de los datos

Base: CAMUS ed_es (conversión de la reedición pública de CAMUS, Leclerc et al., IEEE TMI 2019),
licencia CC BY-NC-SA 4.0. Regenerar: `pixi run exportar`, `pixi run verificar`,
`pixi run describir`. Inspección visual: `pixi run ver-paciente`.

## Datos

| Partición | Pacientes | Cuadros | Vistas Good / Medium / Poor | Mujeres | Edad (media ± DE) | FE publicada (media ± DE, rango) | FE < 45 % |
|---|---:|---:|---|---:|---|---|---:|
| train | 400 | 1600 | 408 / 302 / 90 | 133 | 65,1 ± 14,3 | 44,5 ± 11,7 % (6–81) | 185 |
| validation | 50 | 200 | 50 / 39 / 11 | 25 | 66,6 ± 14,7 | 43,6 ± 12,4 % (6–68) | 25 |
| test | 50 | 200 | 47 / 38 / 15 | 12 | 63,5 ± 14,5 | 44,7 ± 12,4 % (5–69) | 21 |

Cada paciente aporta 4 cuadros: vistas apicales 2CH y 4CH, en fin de diástole (ED) y fin de
sístole (ES). Cuadros 2D en escala de grises (uint8) de tamaño variable (323–1181 × 292–973 px,
relación alto/ancho ≈ 1,21 en casi todos) con espaciado 0,308 × 0,308 mm en todos los cuadros.
Máscara experta del mismo tamaño: 0 fondo, 1 cavidad del VI, 2 miocardio del VI, 3 aurícula
izquierda. La segmentación del TP usa sólo la cavidad (máscara == 1).

Las tres particiones son comparables en FE (`fig_fe_particiones.png`) y en área media de la
cavidad (≈ 30 cm² en ED y ≈ 19 cm² en ES). Test tiene menos mujeres (12 de 50 pacientes, 24 %,
frente a 33 % en train) y algo más de vistas Poor (15 % frente a 11 %).

## Exportación (`scripts/01_exportar.py`)

Misma lógica y mismos nombres que `ver_camus.py` (`CAMUS_PNG/Ecografias/{particion}/{paciente}_{vista}_{fase}.png`
y `Mascaras/…`): los PNG se copian byte a byte desde el Parquet, sin decodificar ni procesar.
Dos agregados:

- El CSV de metadatos conserva también las columnas que `ver_camus.py` descartaba: calidad de
  imagen por vista (`image_quality`), sexo, edad, frecuencia de cuadro, índices ED/ES,
  `phase_direction` y `cfg_phase_reliable`. La calidad se usa en la Parte 1.5 y en la Parte 5.
- El SHA-256 de cada Parquet se guarda en `config/parquet_sha256.json` y se verifica en cada
  exportación: todos trabajamos con los mismos archivos.

## Controles (`verificacion.csv`, `cuadros.csv`)

Todos los controles bloqueantes pasan en los 2000 cuadros:

| Control | Resultado |
|---|---|
| Cuadros por partición | 1600 / 200 / 200 |
| 4 cuadros por paciente (2CH/4CH × ED/ES) | 500 de 500 pacientes |
| Cada paciente en una sola partición | sin pacientes compartidos |
| Imagen de un canal, mismas dimensiones que su máscara y que `height`/`width` | 2000 de 2000 |
| Etiquetas en {0, 1, 2, 3} y cavidad no vacía | 2000 de 2000 |
| Espaciado positivo | 0,308 mm en todos |
| FE, sexo y edad iguales en los 4 cuadros del paciente | 500 de 500 |

Controles informativos:

- La cavidad es un único componente conexo en todas las máscaras.
- En las 1000 vistas el área de la cavidad es mayor en ED que en ES: no hay fases invertidas
  en las máscaras.
- El dataset marca 2 vistas con fase poco confiable (`cfg_phase_reliable = False`):
  patient0185 2CH (train) y **patient0217 2CH (test)**. Se conservan; hay que tenerlas presentes
  al interpretar el error de FE de ese paciente.
- 21 vistas tienen la secuencia original invertida (`phase_direction = reverse`; 19 en train,
  2 en test). Como el área ED > ES se cumple en todas, la conversión eligió bien los cuadros.

## Hallazgos para el resto del pipeline

- **Orientación:** el vértice del sector (donde está el ápex) queda a la izquierda y el eje
  largo del VI es aproximadamente horizontal, no vertical como en la presentación clínica
  habitual. No cambia la segmentación ni los volúmenes (espaciado isotrópico), pero cualquier
  heurística de ápex/base (Parte 4) tiene que contemplarlo.
- **Sector de adquisición:** ~46 % de cada cuadro vale exactamente 0 (fuera del abanico) y
  dentro del sector no hay ningún píxel en 0. El sector se obtiene sin ambigüedad con
  `imagen > 0` y se excluye de toda estadística de intensidad (Parte 1.5) y del realce (Parte 2).
- **La calidad es por vista, no por paciente:** 208 pacientes tienen calidad distinta en 2CH y
  4CH (ED y ES de una misma vista siempre coinciden).

## Pacientes de desarrollo (`config/pacientes_desarrollo.json`)

Para inspeccionar preprocesamiento, geometría y widget se fijaron tres pacientes de train, uno
por nivel de calidad y con la misma calidad en ambas vistas (semilla 42): **patient0039** (Good,
FE 58 %), **patient0398** (Medium, FE 48 %) y **patient0337** (Poor, FE 34 %). Nunca se usan
pacientes de test para inspeccionar. `pacientes_desarrollo.png` muestra sus 4 cuadros con las
tres estructuras expertas; se revisaron también en napari y las máscaras coinciden con la
anatomía. patient0039 es además el cuadro más grande del dataset (1181 × 973 px, corazón chico
en un sector profundo): un caso exigente para el redimensionado.

## Archivos

| Archivo | Contenido |
|---|---|
| `verificacion.csv` | una fila por control: ok, bloqueante, casos, detalle |
| `cuadros.csv` | una fila por cuadro: metadatos, tamaño, etiquetas, área por etiqueta, componentes |
| `resumen_particiones.csv` | la tabla de arriba, completa |
| `fig_fe_particiones.png` | distribución de la FE publicada por partición |
| `fig_tamanos.png` | tamaños de los cuadros por partición |
| `pacientes_desarrollo.png` | los 4 cuadros de los pacientes de desarrollo con contornos expertos |
