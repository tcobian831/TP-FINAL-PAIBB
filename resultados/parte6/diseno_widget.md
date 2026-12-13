# Parte 6 — Diseño del widget de Napari (propuesta, antes de programar)

**Qué pide la consigna:** un widget ejecutable en Napari que permita cargar imágenes del dataset
como capas, ejecutar las etapas del procesamiento y ver los resultados intermedios y finales como
capas. Se entrega con código, `pixi.toml` y README, y la cátedra tiene que poder ejecutarlo sin
modificar el código.

**Qué pide el plan (6.1):** elegir partición y paciente, un botón de inferencia, dos selectores de
origen de máscara (ED y ES), las cuatro ecografías con máscaras y ejes, y el panel de VFD, VFS y
FE, con el motivo de la falla junto al cuadro que falla.

**Regla de implementación:** archivos nuevos (`widget_tp_final.py` y `src/camus/ui/`). No se
modifica ningún módulo existente (`preproceso`, `datos`, `calidad`, `red`, `simpson`, `estudio`);
el widget sólo los llama. Así los números del widget son, por construcción, los mismos que los de
los scripts.

## Ventana

Un visor de Napari, con un panel lateral de **5 solapas** que siguen las etapas del TP en orden, y
un **informe de texto fijo** debajo del visor donde cada operación escribe lo que hizo, con
parámetros y resultados (como en el TP3).

```
pixi run widget
```

### Disposición de las capas

Los 4 cuadros del paciente se ubican en una grilla 2 × 2 (filas = vistas 2CH y 4CH; columnas =
ED y ES), separados mediante un desplazamiento (`translate`) en mm, con escala = espaciado. Así
todas las capas de un cuadro quedan superpuestas en su celda, la regla de Napari marca mm reales y
se pueden encender o apagar capas sin que se desarme la grilla. El nombre de cada capa empieza por
el cuadro (`2CH ED · …`) y se agrupan por etapa.

## Solapa 1 · Datos (etapa 1: contextualización)

| Control | Qué hace |
|---|---|
| Partición (train / validation / test) | filtra la lista de pacientes |
| Paciente (lista con búsqueda) | muestra al lado calidad 2CH/4CH, FE publicada y avisos del dataset (p. ej. fase poco confiable) |
| Accesos rápidos | pacientes de desarrollo (0039 / 0398 / 0337) y casos de la demo (0231 efecto por fase, 0246 compensación) |
| **Cargar paciente** | agrega los 4 cuadros y la máscara experta completa (cavidad, miocardio, aurícula) |

Capas: `ecografía` (Image) y `máscara experta` (Labels 0–3).

## Solapa 2 · Preprocesamiento (etapa 2: mejoramiento, Partes 1.5 y 2)

| Control | Qué hace |
|---|---|
| **Diagnóstico de ruido** (cuadro elegido o los 4) | sector de adquisición y ROIs de cavidad / miocardio como capas; informe con σ robusto, CNR, AUC, contraste del borde, grano de speckle y la mediana de su calidad en train+validation para comparar |
| **Ver entrada de la red** | configuración `base` / `nlm_clahe` / `clahe` (descartada): agrega la imagen de 256 × 256 que ve la U-Net, llevada a la grilla original para superponerla |
| Comparar realces | muestra lado a lado sin filtrar / NLM / CLAHE / NLM + CLAHE en el cuadro elegido |

Capas: `sector`, `ROIs ruido` (Labels), `entrada base`, `entrada nlm_clahe` (Image, ocultas por defecto).

## Solapa 3 · Segmentación (etapa 3: U-Net)

| Control | Qué hace |
|---|---|
| Modelo: `base` (elegido) / `nlm_clahe` | carga los pesos verificando firma y huella (`estudio.cargar`) |
| **Segmentar los 4 cuadros** | corre la U-Net en CPU (~0,3 s el paciente) |
| Mostrar | probabilidad, máscara U-Net, mapa de errores (verde acierto, rojo sobra, azul falta) |

Capas: `probabilidad U-Net` (Image), `cavidad U-Net` (Labels), `errores vs experto` (Labels).
Informe: Dice por cuadro y medio, umbral y posprocesamiento del modelo.

## Solapa 4 · Simpson y FE (etapas 3 y 4: medición y diagnóstico)

El corazón del widget y de la pregunta del TP.

| Control | Qué hace |
|---|---|
| **Origen en ED**: experto / U-Net | qué contornos se usan en diástole |
| **Origen en ES**: experto / U-Net | qué contornos se usan en sístole |
| Convención de altura: por fase (plan) / común (notebook CAMUS) | ver GUIA_345 §4 |
| Mostrar geometría | eje base–ápex, cierre mitral y los 20 cortes de cada vista, del origen elegido |

Cambiar un selector **no vuelve a inferir**: recalcula con los resultados ya guardados del
paciente y actualiza las capas y el panel.

**Panel de resultados** (tabla siempre visible en la solapa):

| | Referencia (experto/experto) | Selección actual | Error |
|---|---:|---:|---:|
| VFD (mL) | … | … | … |
| VFS (mL) | … | … | … |
| FE (%) | … | … | … pp |

Debajo: FE publicada en CAMUS, las cuatro combinaciones (ref / sólo ED / sólo ES / ambas) en una
línea, qué fase domina y si hay compensación. Si un cálculo falla se muestra el motivo junto al
cuadro (p. ej. "4CH ES · eje fuera en corte 8") y el valor queda vacío, nunca en 0.

Capas: `eje`, `cortes`, `cierre mitral` (Shapes).

## Solapa 5 · Resultados (reproducibilidad)

| Control | Qué hace |
|---|---|
| Comparar con el CSV | busca al paciente en `parte4/validacion/pacientes.csv` o `parte5/pacientes.csv` y marca ✓ si el widget reproduce los valores |
| **Guardar en el CSV acumulativo** | agrega la medición (paciente, modelo, orígenes, convención, VFD, VFS, FE, Dice) a `resultados/registro_experimentos.csv` con `parte = 6` |
| Captura | guarda una captura del visor en `resultados/parte6/capturas/` |
| Abrir carpetas | resultados de cada parte |

## Pruebas automáticas (sin abrir ventanas)

- Abrir el widget, cargar un paciente de validación, segmentar y comprobar que las 4 FE coinciden
  con `parte4/validacion/pacientes.csv`.
- Cambiar los selectores y comprobar que no se vuelve a inferir y que la FE corresponde a la
  combinación elegida.
- Un paciente con una falla geométrica (patient0294) muestra el motivo y deja el valor vacío.

## Orden de implementación

1. Ventana, solapa Datos y disposición 2 × 2 de capas.
2. Segmentación y Simpson + panel (lo que pide el plan).
3. Pruebas automáticas de reproducción.
4. Preprocesamiento (diagnóstico de ruido y entradas).
5. Resultados (CSV, capturas).
