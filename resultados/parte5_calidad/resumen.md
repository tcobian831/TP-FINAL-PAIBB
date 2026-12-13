# Cruce de la calidad de imagen con la segmentación y la FE (complemento de la Parte 5)

Regenerar: `pixi run cruce-calidad` (~4 min, por el bootstrap). Código: `scripts/08_cruce_calidad.py`.
Usa las medidas por cuadro de la Parte 1.5 (`parte1_5/ruido_por_cuadro.csv`) y los resultados de
las Partes 3 a 5 (`parte3/dice_validacion.csv`, `parte4/validacion/cuadros.csv`, `parte5/cuadros.csv`,
`parte5/pacientes.csv`). No se entrenó ni se volvió a evaluar nada: sólo se cruzan resultados ya
congelados.

**Método estadístico.** Correlación de Spearman (no supone relación lineal ni normalidad). Los 4
cuadros de un paciente no son independientes, así que el **IC 95 % se obtiene remuestreando
pacientes completos** (bootstrap por paciente, 5000 repeticiones, semilla 42). Una correlación se
considera clara cuando su IC no incluye el 0.

## A. ¿Las imágenes de peor calidad se segmentan peor? Sí, y lo mide mejor el borde

`fig_dice_calidad.png`, `correlaciones.csv`, `por_calidad.csv`. Modelo elegido (base), por cuadro.

| Medida de la Parte 1.5 vs Dice | Test (200 cuadros, 50 pacientes) | Validación (réplica) |
|---|---|---|
| **Contraste del borde endocárdico** | **ρ = 0,31 [0,16; 0,45]** | **ρ = 0,32 [0,18; 0,46]** |
| AUC cavidad vs miocardio | ρ = 0,25 [0,10; 0,39] | ρ = 0,15 [−0,05; 0,35] |
| CNR cavidad-miocardio | ρ = 0,15 [−0,02; 0,31] | ρ = 0,13 [−0,06; 0,32] |
| σ robusto en la cavidad | ρ = −0,19 [−0,35; −0,02] | ρ = −0,15 [−0,32; 0,04] |

| Calidad CAMUS | Dice medio en test | Dice medio en validación |
|---|---:|---:|
| Good | 0,933 (n = 94) | 0,934 (n = 100) |
| Medium | 0,917 (n = 76) | 0,925 (n = 78) |
| Poor | 0,892 (n = 30) | 0,907 (n = 22) |

- El **contraste del borde** es la medida que mejor anticipa el Dice, y es la única cuya
  correlación se repite igual en los dos conjuntos. Tiene sentido: mide cuánto se destaca del
  speckle justamente el borde que la red tiene que encontrar. El CNR, que compara regiones
  completas, casi no se relaciona con el Dice.
- La etiqueta de calidad también ordena el Dice: Good > Medium > Poor (Kruskal-Wallis p < 0,001
  en ambos conjuntos).
- La relación es **moderada** (ρ ≈ 0,3). La calidad de imagen explica parte del error, no todo: hay
  cuadros de buen contraste con Dice bajo y al revés (forma atípica, ápex cortado, etc.).

## B. ¿Los pacientes de peor calidad tienen más error de FE? Sí

`fig_error_fe_contraste.png`, `pacientes_test.csv`. Test, 44 pacientes con las cuatro FE válidas
(altura por fase). x = contraste de borde medio de los cuadros que intervienen en cada cálculo.

| Error de FE | ρ con el contraste de borde |
|---|---|
| \|error\| con ambas fases automáticas | **−0,48 [−0,70; −0,17]** |
| \|error\| con sólo ED automática | −0,40 [−0,62; −0,14] |
| \|error\| con sólo ES automática | −0,45 [−0,67; −0,16] |

- **A menor contraste de borde, mayor error de FE.** La relación es más fuerte por paciente que por
  cuadro, porque el error de FE acumula los errores de cuatro contornos.
- Los tres errores mayores a 15 pp (patient0217, 0231 y 0262) son de pacientes con contraste medio
  < 1,15 y alguna vista Medium o Poor. Con contraste medio > 1,5 el error no supera 5 pp.
- Coincide con el resultado de la Parte 5 de que **ES domina el error**: en sístole la cavidad es
  más chica y el mismo error de borde pesa más en el volumen.
- n = 44: el IC es ancho. Se reporta como asociación, no como predictor clínico.

## C. ¿NLM + CLAHE ayuda en las imágenes difíciles? No: ayuda un poco en las buenas

`fig_nlm_vs_base.png`, `nlm_vs_base.csv`. Validación, diferencia pareada de Dice por cuadro
(nlm_clahe − base; las dos redes se entrenaron igual, sólo cambia el preprocesamiento).

| Grupo | n | Dice base | Dice nlm_clahe | Δ medio | % cuadros que mejora | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| Good | 100 | 0,934 | 0,937 | +0,004 | 57 % | 0,02 |
| Medium | 78 | 0,925 | 0,913 | −0,011 | 37 % | 0,002 |
| Poor | 22 | 0,907 | 0,882 | −0,025 | 45 % | 0,22 |
| Todos | 200 | 0,927 | 0,922 | −0,005 | 48 % | 0,37 |

La hipótesis era que el filtro de speckle ayudaría donde hay más ruido. Pasó lo contrario: NLM +
CLAHE mejora levemente las imágenes Good y empeora las Medium y Poor. Una explicación compatible
con la Parte 2: en las imágenes de bajo contraste el borde es débil, y NLM con σ fijo lo suaviza
junto con el speckle, mientras que CLAHE realza el ruido residual. La U-Net base, en cambio, aprende
a integrar el contexto sin perder ese borde. En promedio la diferencia es nula (p = 0,37), por eso
se eligió base, el modelo más simple.

Los p por grupo no corrigen por comparaciones múltiples ni por la dependencia entre cuadros del
mismo paciente: se leen como tendencia.

## Conclusiones para el informe

1. **El diagnóstico de calidad de la Parte 1.5 sirve para anticipar el error:** el contraste del
   borde endocárdico, medido sin la red, se correlaciona con el Dice (ρ ≈ 0,3, replicado) y con el
   error de FE del paciente (ρ ≈ −0,5).
2. **La calidad de imagen es una fuente de error de FE**, además de la fase (ES > ED).
3. **El preprocesamiento clásico no compensa la baja calidad para la U-Net:** mejorar la imagen
   según medidas sin referencia no se tradujo en mejor segmentación, y en las imágenes difíciles
   la empeoró. Una mejora posible sería un σ adaptado a cada imagen o entrenar con aumentos de
   degradación en lugar de filtrar.

## Archivos

| Archivo | Contenido |
|---|---|
| `correlaciones.csv` | todas las ρ con IC 95 % por bootstrap de pacientes |
| `por_calidad.csv` | Dice por calidad CAMUS en test y validación |
| `pacientes_test.csv` | contraste medio y errores de FE por paciente de test |
| `nlm_vs_base.csv` | Dice de las dos variantes por calidad y por tercil de contraste |
| `fig_dice_calidad.png`, `fig_error_fe_contraste.png`, `fig_nlm_vs_base.png` | figuras |
