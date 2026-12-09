# Parte 1.5 — Diagnóstico de ruido, speckle y calidad de imagen

Regenerar: `pixi run diagnostico-ruido` (2000 cuadros, ~5 min). Código: `src/camus/calidad.py`,
`scripts/04_diagnostico_ruido.py`. Contenidos de las Clases II (diagnóstico de ruido y
artefactos) y IV (evaluación de calidad sin referencia).

**Pregunta:** ¿qué degrada las ecografías de CAMUS, cómo se mide y cómo se relaciona con la
calidad que declara el dataset? Esto fundamenta el preprocesamiento (Parte 2) y prepara el
cruce con el error de segmentación y de FE (Parte 5).

## Método

- **Sector de adquisición:** fuera del abanico la imagen vale exactamente 0 (y dentro no hay
  ningún 0). Sector = `imagen > 0`, cerrado, sin huecos, mayor componente. Ninguna medida usa
  píxeles fuera del sector.
- **ROIs anatómicas sin dibujar a mano:** la máscara experta da dos regiones de contenido
  conocido. **Cavidad (1)** = sangre, la región más homogénea; **miocardio (2)** = tejido.
  Ambas intersectadas con el sector y erosionadas 3 px para no mezclar el borde.
- **Medidas por cuadro:** media, desvío, σ robusto (1,4826·MAD), asimetría y curtosis por ROI;
  CNR = |μ_mio − μ_cav| / √(σ²_mio + σ²_cav); **AUC cavidad vs miocardio** (probabilidad de que
  un píxel de miocardio sea más brillante que uno de cavidad: separabilidad sin umbral, invariante
  a transformaciones monótonas globales); **contraste del borde endocárdico** (gradiente medio
  sobre el borde de la cavidad / gradiente medio en su interior); relación desvío local – media
  local (ventanas 7 × 7); σ por MAD de la subbanda HH1 (wavelet db2) y por diferencias entre
  vecinos; **autocorrelación del residuo** (imagen − media local gaussiana σ = 6 px) y su
  longitud de correlación (desplazamiento donde cae a 0,5).
- **Conjuntos:** las conclusiones salen de train + validation (1800 cuadros). Test se mide igual,
  sólo para cruzarlo en la Parte 5 con el error; no se usa para decidir nada.

## Resultados

### El ruido es speckle: dependiente de la señal y espacialmente correlacionado

`fig_modelo_ruido.png`:

- **(b) Histogramas:** la cavidad es asimétrica a derecha (asimetría mediana 1,47, curtosis
  3,28): no es gaussiana. Tiene una cola de valores brillantes (trabéculas, músculos papilares,
  clutter) que infla el desvío clásico (21,0) respecto del robusto (16,3).
- **(c) Dependencia con la señal:** el desvío local crece con la media local (correlación de
  Spearman por bins = 1 en la mediana de los cuadros; coeficiente de variación local ≈ 0,12)
  hasta ~170 y después cae por saturación cerca de 255. Un ruido aditivo daría una curva plana.
  Es el comportamiento del speckle, multiplicativo en amplitud y parcialmente atenuado por la
  compresión logarítmica del modo B.
- **(d) Correlación espacial:** el residuo tarda varios píxeles en decorrelacionarse. El grano
  mide ~1,9 px (0,58 mm) en x y ~3,6 px (1,11 mm) en y, mientras que los mismos píxeles
  desordenados al azar caen a 0 en el primer desplazamiento. El grano es más largo en la
  dirección lateral del haz (vertical, porque el ápex está a la izquierda), como se espera de la
  celda de resolución del ecógrafo.

**Consecuencia para estimar el ruido:** los estimadores de la Clase II que suponen ruido blanco
lo subestiman mucho, porque el speckle casi no tiene energía en la escala de un píxel (además,
la conversión de barrido interpola la imagen). σ por wavelet HH1 = 0,90 y por diferencias = 5,2,
frente a 16,3 medido en la cavidad (18 y 3 veces menos, en mediana). **En estas imágenes el ruido
se mide en ROIs homogéneas, no con estimadores globales de alta frecuencia.**

### La calidad declarada por CAMUS se ve en las medidas objetivas

`fig_calidad.png`, `pruebas_calidad.csv` (Kruskal-Wallis entre Good / Medium / Poor,
916 / 682 / 202 cuadros):

| Medida | Good | Medium | Poor | p |
|---|---:|---:|---:|---:|
| Contraste del borde endocárdico | 1,49 | 1,35 | 1,29 | 2·10⁻⁴⁹ |
| AUC cavidad vs miocardio | 0,878 | 0,867 | 0,841 | 8·10⁻¹² |
| CNR cavidad-miocardio | 1,08 | 1,06 | 0,98 | 9·10⁻⁷ |
| σ robusto en cavidad | 16,3 | 16,3 | 17,8 | 1·10⁻⁸ |
| Media de la cavidad | 62,9 | 68,2 | 68,5 | 1·10⁻⁶ |

La diferencia más fuerte está en el **borde**, que es justo lo que la red tiene que encontrar.
En las imágenes Poor la cavidad es más clara (más clutter) y algo más ruidosa, y el borde se
destaca menos del speckle. Las diferencias son graduales y las distribuciones se superponen
mucho (Spearman con la calidad ≤ 0,35 en valor absoluto): la etiqueta Good/Medium/Poor es una
valoración global del experto y no reemplaza una medida por cuadro. Por eso en la Parte 5 se
cruzará el error con ambas: la etiqueta y las medidas continuas (`ruido_por_cuadro.csv`).

Por vista y fase las diferencias son chicas: 4CH tiene algo más de contraste de borde que 2CH
(1,45 vs 1,38) y ES algo más de CNR que ED (1,10 vs 1,03).

### Máscaras expertas fuera del sector

`fig_fuera_sector.png`. Los contornos expertos no se limitan a lo visible: donde el abanico corta
el corazón, el experto continuó la anatomía.

| Estructura | Cuadros con algo fuera del sector | Con más del 1 % de su área | Máximo |
|---|---:|---:|---:|
| Miocardio (2) | 1610 (80 %) | 1428 | 44 % |
| Aurícula (3) | 814 | 735 | 100 % |
| **Cavidad (1)** | **103** | **35** | **8,5 %** |

Para la cavidad, que es lo que se segmenta y mide, el efecto es raro y chico, y aparece sobre
todo en vistas Poor con el ápex cortado. **Decisión:** las máscaras expertas se conservan tal
cual, porque son la referencia y su área entra en el volumen. Las ROIs de ruido se recortan al
sector. Es esperable que en esos ~35 cuadros la U-Net subestime algo la cavidad, porque no ve esa
zona; queda como limitación a discutir.

## Qué se lleva el resto del trabajo

1. El preprocesamiento debe tratar **speckle correlacionado**, no ruido blanco: filtros que
   promedian regiones o parches (mediana, NLM, difusión), parametrizados con el σ medido en ROIs
   (Parte 2).
2. Las medidas por cuadro (contraste de borde, AUC, σ) y la etiqueta de calidad quedan en
   `ruido_por_cuadro.csv` para relacionarlas en la Parte 5 con el Dice y el error de FE.
3. Paciente a vigilar en test: patient0217 2CH (fase marcada poco confiable por el dataset).

## Archivos

| Archivo | Contenido |
|---|---|
| `ruido_por_cuadro.csv` | una fila por cuadro (2000) con todas las medidas |
| `resumen_por_calidad.csv` | mediana [Q1, Q3] por calidad, vista, fase y vista × fase |
| `pruebas_calidad.csv` | Kruskal-Wallis y Spearman de cada medida con la calidad |
| `fig_modelo_ruido.png` | ROIs, histogramas, desvío vs media local y autocorrelación |
| `fig_calidad.png` | medidas objetivas según la calidad declarada |
| `fig_fuera_sector.png` | los cuadros con más cavidad fuera del sector |
