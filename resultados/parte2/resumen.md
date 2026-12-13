# Parte 2 — Preprocesamiento de entrada de la U-Net

Regenerar: `pixi run comparar-filtros` (~1 min), `pixi run control-preproceso`,
`pixi run preparar-entradas`. Código: `src/camus/preproceso.py`, `src/camus/entradas.py`,
`scripts/05_comparar_filtros.py`, `scripts/06_control_preproceso.py`,
`scripts/07_preparar_entradas.py`. Parámetros: `config/preproceso.json`. Contenidos de las
Clases III (denoising y restauración) y IV (realce y evaluación antes/después).

## Pipeline

1. Leer el PNG como imagen de un canal (uint8).
2. **Redimensionar sin deformar:** lado mayor = 256 px. Bilineal para la ecografía, vecino más
   cercano para la máscara (cavidad = máscara == 1). Se registran tamaño original, tamaño
   redimensionado y relleno por lado.
3. **Realce** según la configuración, sobre el cuadro redimensionado y antes del relleno, para
   que el relleno negro no entre en los histogramas de CLAHE.
4. **Relleno negro centrado** hasta 256 × 256 e intensidad / 255.
5. **Inversa (inferencia):** sigmoide → quitar relleno → reescalar las *probabilidades* con
   interpolación bilineal al tamaño original → recién ahí aplicar el umbral. Los volúmenes se
   miden en esa grilla con el espaciado original.

El fondo fuera del sector se mantiene en 0 después del realce. CLAHE (y NLM + CLAHE) llevaban esos
píxeles de 0 a 2–3, lo que crearía un escalón artificial contra el relleno (que vale 0) y la red
podría aprenderlo. En CAMUS el 0 sólo aparece fuera del sector, así que se restituye.

## Elección del realce: comparación sin entrenar

**Pregunta:** el plan original comparaba *base* contra *CLAHE*. Con el diagnóstico de la Parte 1.5
(el ruido es speckle correlacionado), ¿qué realce conviene probar como segunda variante?

**Método** (`filtros_por_cuadro.csv`, `filtros_resumen.csv`): 200 cuadros de train (50 pacientes
elegidos con semilla 42; validación y test no se tocan) llevados a 256 px, como los ve la red.
Los parámetros se derivan del σ de cada cuadro (σn = σ robusto en la cavidad, Clase III). Cada
salida se compara **de a pares** con la imagen sin filtrar, con las ROIs expertas reducidas a 256 px.

| Variante (parámetros) | AUC cav-mio | ΔAUC (% cuadros que mejora) | ΔCNR | Δ contraste de borde (% mejora) | σ cavidad | SSIM vs sin filtrar |
|---|---:|---|---:|---|---:|---:|
| Sin filtrar (bilineal) | 0,873 | — | — | — | 16,3 | 1 |
| Redimensionado por área | 0,880 | +0,005 (90 %) | +0,02 | +0,02 (85 %) | 16,3 | 0,994 |
| Gaussiano (σ = 1 px) | 0,896 | +0,020 (99 %) | +0,10 | +0,18 (95 %) | 14,8 | 0,903 |
| Mediana (5 × 5) | 0,903 | +0,026 (99 %) | +0,13 | +0,36 (98 %) | 13,3 | 0,832 |
| Bilateral (d 5, σr = 2σn, σs 1,5) | 0,896 | +0,019 (100 %) | +0,08 | +0,21 (100 %) | 14,8 | 0,924 |
| NLM (h = 0,8σn, parche 5, distancia 6) | 0,910 | +0,031 (98 %) | +0,11 | **+1,15 (99 %)** | **11,9** | 0,797 |
| Difusión anisotrópica (κ = 2σn, 10 it.) | 0,909 | +0,030 (99 %) | +0,14 | +0,53 (96 %) | 13,3 | 0,821 |
| **CLAHE (clip 2, grilla 8 × 8)** | **0,845** | **−0,027 (18 %)** | −0,06 | **−0,29 (2 %)** | 28,2 | 0,898 |
| NLM + CLAHE (σn por cuadro) | 0,912 | +0,037 (96 %) | +0,20 | +0,78 (97 %) | 17,8 | 0,810 |
| **NLM + CLAHE (σ fijo = 16,31, elegido)** | **0,915** | **+0,037 (95 %)** | **+0,21** | +0,76 (98 %) | 17,8 | 0,812 |

(Valores: medianas sobre los 200 cuadros; Δ = filtrado − sin filtrar en el mismo cuadro.
`fig_filtros_metricas.png` muestra las distribuciones de Δ y `fig_filtros_ejemplo.png` un caso.)

**Lectura:**

- **CLAHE sola empeora la imagen para esta tarea.** Duplica el speckle en la cavidad (σ 16 → 28)
  porque realza localmente cualquier variación, también la del ruido. La separabilidad
  cavidad-miocardio baja en el 82 % de los cuadros y el contraste del borde en el 98 %. Su CNR
  también baja, así que no es un artefacto de la medida.
- **Todos los filtros de speckle mejoran la separabilidad** en casi todos los cuadros. Los que
  promedian regiones o parches parecidos (NLM, difusión anisotrópica, mediana) son los que más
  ganan, en línea con un ruido correlacionado de grano 2–4 px. NLM es el que más realza el borde
  respecto del speckle de la cavidad.
- **NLM antes de CLAHE** cambia el resultado de CLAHE: primero se quita el speckle y después el
  realce de contraste local actúa sobre estructuras y no sobre ruido. Da la mayor AUC y el mayor
  CNR de todas las variantes. CLAHE vuelve a amplificar parte de la fluctuación residual (σ en la
  cavidad 17,8, apenas mayor que sin filtrar), pero ahora la diferencia entre cavidad y miocardio
  crece más que esa fluctuación.
- **Redimensionar por área** (que promedia en vez de muestrear) mejora muy poco (+0,005). Se
  mantiene la interpolación bilineal del plan.

**Decisión:** se entrenan **dos variantes, `base` y `nlm_clahe`**, el mismo número que en el plan
original. CLAHE sola queda descartada con la evidencia de arriba. Entre NLM solo y NLM + CLAHE se
eligió el segundo: tiene la mayor separabilidad cavidad-miocardio, que es lo que define el borde
a segmentar, y conserva el realce de contraste que motivaba la propuesta original. La diferencia
con NLM solo es chica (ΔAUC +0,037 vs +0,031).

**σ fijo = 16,31.** En inferencia no hay máscara experta para estimar σ en la cavidad, así que el
filtro necesita un parámetro fijo. Se tomó la mediana del σ robusto en la cavidad a 256 px en los
200 cuadros de train (q05–q95: 10,3–25,2). Con σ fijo la mejora es la misma que con σ por cuadro
(ΔAUC +0,037 en ambos; mejora el 95 % frente al 96 % de los cuadros). h = 0,8·σ, parche 5 × 5 y
distancia de búsqueda 6 son los valores habituales de NLM (Clase III). El filtro tarda ~0,09 s
por imagen. Contra del σ fijo: en los cuadros muy reducidos (p. ej. patient0039, escala 0,22)
el redimensionado ya promedió buena parte del speckle y σ = 16,31 lo sobre-suaviza, con un
aspecto "plástico" (`fig_antes_despues.png`, primera fila). Son pocos cuadros. Si la Parte 3
mostrara peor Dice en ellos, la alternativa sería escalar σ con el factor de reducción.

**Límite de esta comparación:** son medidas sobre la imagen, no sobre la segmentación. La U-Net
aprende sus propios filtros y puede compensar parte del speckle por sí sola. Si `nlm_clahe` mejora
el Dice lo decide la validación de la Parte 3. Si no lo mejora, también es un resultado: la red
ya extrae lo que el filtro le facilita.

**Resultado en la Parte 3 (agregado después del entrenamiento).** Con el mismo entrenamiento,
`nlm_clahe` no superó a `base` en validación: Dice 0,920 frente a 0,927, así que se eligió `base`.
Por calidad, NLM + CLAHE mejoró levemente los cuadros Good (+0,004) y empeoró los Medium (−0,011) y
Poor (−0,025): `resultados/parte5_calidad/resumen.md`. Mejorar la imagen según medidas sin
referencia no se tradujo en mejor segmentación. La U-Net aprende sus propios filtros, y en las
imágenes de bajo contraste el σ fijo suaviza también el borde débil.

## Control: ida y vuelta (`ida_y_vuelta_por_cuadro.csv`, `fig_ida_y_vuelta.png`)

La máscara experta se llevó a 256 px (vecino más cercano) y de vuelta al tamaño original
(bilineal + umbral 0,5) en los 2000 cuadros. Es el techo que impone el remuestreo: ninguna
segmentación hecha a 256 px puede superarlo.

| | train | validation | test |
|---|---:|---:|---:|
| Dice medio ± DE | 0,987 ± 0,004 | 0,988 ± 0,004 | 0,987 ± 0,004 |
| Dice mínimo | 0,942 | 0,971 | 0,974 |
| Error de área de la cavidad (media ± DE) | −0,005 ± 0,23 % | +0,002 ± 0,23 % | −0,002 ± 0,22 % |

El remuestreo no sesga el área (error medio ≈ 0) y su dispersión (±0,2 %) es despreciable frente
al error de una segmentación: **no limita la medición de volúmenes**. La pérdida crece cuanto
más se reduce el cuadro. Los peores casos son cavidades chicas en cuadros grandes (escala 0,22–0,41).

`fig_antes_despues.png`: los pacientes de desarrollo en tamaño original y como entrada de la red
(`base`, `nlm_clahe` y la descartada `clahe`), con la cavidad experta y el relleno marcado.

## Entradas pre-calculadas (`data/entradas/`, no versionado)

`preproceso.preparar()` da la entrada de cualquier cuadro en el momento (se usa en el widget y en
la evaluación). Para entrenar, filtrar con NLM en cada época agregaría ~2,5 min por época, así que
`pixi run preparar-entradas` deja las 2000 entradas de cada configuración en
`data/entradas/{base,nlm_clahe}/{particion}.npz`: imagen (uint8, sin pérdida), cavidad, clave del
cuadro y transformación para la inversa (~100 MB en total, ~3 min).

Cada archivo guarda una **huella**: un hash de los parámetros, la versión del preprocesamiento y
el SHA-256 de los Parquet. Si cambia cualquiera de ellos, `entradas.cargar()` regenera el archivo
solo, así nunca se entrena con entradas desactualizadas. El script comprueba que el archivo
coincide bit a bit con `preproceso.preparar()`.

| Configuración | Huella |
|---|---|
| base | `efada83edf97d89d` |
| nlm_clahe | `3f2c76967f775a0b` |

## Archivos

| Archivo | Contenido |
|---|---|
| `filtros_por_cuadro.csv` | medidas de cada variante en cada uno de los 200 cuadros |
| `filtros_resumen.csv` | medianas, Δ pareados, % de mejora y Wilcoxon por variante |
| `fig_filtros_metricas.png` | distribución de Δ AUC, Δ CNR, Δ contraste de borde y SSIM |
| `fig_filtros_ejemplo.png` | todas las variantes sobre patient0398 4CH ED |
| `ida_y_vuelta_por_cuadro.csv`, `ida_y_vuelta_resumen.csv` | control de remuestreo |
| `fig_ida_y_vuelta.png` | Dice de ida y vuelta según la escala y error de área |
| `fig_antes_despues.png` | entrada de la red de los pacientes de desarrollo |
