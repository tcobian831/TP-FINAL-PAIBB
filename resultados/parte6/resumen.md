# Parte 6 — Widget de Napari

Abrir: `pixi run widget` (después de `pixi run descargar` y `pixi run exportar`; ver el inicio
rápido del README). Código: `widget_tp_final.py` y `src/camus/ui/` (`sesion.py`, `capas.py`,
`ventana.py`). Pruebas: `tests/test_widget.py`. Diseño previo: `diseno_widget.md`.

## Qué cumple

| Requisito | Dónde |
|---|---|
| Consigna: cargar imágenes del dataset como capas | solapa Datos: partición y paciente, 4 cuadros con la máscara experta |
| Consigna: ejecutar las etapas y ver resultados intermedios y finales como capas | una solapa por etapa: Preproceso → Segmentar → Simpson y FE → Resultados |
| Consigna: ejecutable sin modificar el código | clon limpio + `pixi install` + `descargar` + `exportar` + `widget`; pesos en el repositorio |
| Plan 6.1: selección de partición y paciente, botón de inferencia | Datos, Segmentar |
| Plan 6.1: selectores de origen de máscara para ED y para ES | Simpson y FE |
| Plan 6.1: 4 ecografías, máscaras, ejes y panel de VFD, VFS y FE | grilla 2 × 2 + tabla de resultados |
| Plan 6.1: si un cálculo falla, el motivo junto al cuadro | rótulo rojo sobre el cuadro ("eje fuera en corte 1") y valores vacíos (—) |
| Plan 6.2: reproducir los valores del CSV | Resultados → Comparar con el CSV; prueba automática |

## Cómo está armado

- **Ventana:** el visor con los 4 cuadros en una grilla 2 × 2 (filas 2CH / 4CH, columnas ED / ES),
  ubicados con `translate` en mm y `scale` = espaciado, así la barra de escala mide mm reales; un
  panel de 5 solapas a la derecha; un informe de texto abajo donde cada operación escribe lo que
  hizo, con parámetros y resultados.
- **Sin cálculos propios:** el widget llama a `estudio.paciente` (Tomás) para la segmentación y
  Simpson, a `preproceso` y `calidad` (Partes 1.5 y 2) para la entrada de la red y el ruido. Sus
  números son, por construcción, los de los scripts. Ningún módulo existente se modificó.
- **La lógica está separada de la interfaz** (`sesion.py` no importa Qt ni Napari), así se puede
  probar sin abrir ventanas.
- **Cambiar la selección no vuelve a inferir:** `estudio.paciente` calcula de una vez las cuatro
  combinaciones de origen en las dos convenciones de altura; los selectores sólo eligen cuál
  mostrar.
- **Modelos:** `base` (elegido) y `nlm_clahe`, con verificación de firma y huella al cargarlos.
  Inferencia en CPU: ~0,4 s por paciente (4 cuadros + Simpson).

## Solapas

| Solapa | Controles | Capas que agrega |
|---|---|---|
| Datos | partición, paciente (con búsqueda), accesos a los 3 pacientes de desarrollo y a los 2 casos de la demo | ecografía, máscara experta (cavidad, miocardio, aurícula) |
| Preproceso | diagnóstico de ruido de un cuadro o de los 4; entrada de la red `base` / `nlm_clahe` / `clahe` o las tres | sector, ROIs de ruido, entrada de la red (llevada a la grilla original) |
| Segmentar | modelo, "Segmentar los 4 cuadros", qué mostrar | probabilidad, cavidad U-Net (contorno amarillo), errores (verde acierto, rojo sobra, azul falta) |
| Simpson y FE | origen en ED, origen en ES, convención de altura, mostrar geometría | eje (rojo), cierre mitral (verde), 20 cortes (amarillo), rótulos y fallas |
| Resultados | comparar con el CSV, guardar en el CSV acumulativo (parte 6), captura, abrir resultados | — |

## Verificación

- **Pruebas automáticas** (`tests/test_widget.py`, 9):
  - reproduce `parte4/validacion/pacientes.csv` en patient0200 y patient0206 (diferencia < 1e-6;
    en la práctica ~1e-14);
  - cambiar los selectores no llama de nuevo a la red;
  - con sólo ES automática, el VFD sigue siendo el experto;
  - patient0294 muestra "eje fuera" y deja la FE vacía;
  - pedir contornos de la U-Net sin segmentar avisa en vez de fallar;
  - la geometría cae dentro de la imagen y el ápex queda a la izquierda;
  - `nlm_clahe` reproduce su Dice de validación;
  - la ventana se arma completa sin pantalla.
- **A mano:** patient0231 (test) con ED experto y ES de la U-Net da FE 30,6 % contra 54,1 % de
  referencia (−23,5 pp), igual que `parte5/pacientes.csv`. La comparación con el CSV dice
  "coincide".
- **Instalación desde cero:** se clonó el repositorio en una carpeta nueva, se instaló con pixi, se
  bajaron los datos de Hugging Face (SHA-256 iguales), se exportó y verificó, pasaron las 47
  pruebas y el widget dio los mismos valores.

## Recorrido para la demostración

1. **Datos** → "patient0231 · efecto por fase": 4 cuadros, calidad *Poor* en las dos vistas, FE
   publicada 45 %.
2. **Preproceso** → "Diagnosticar ruido" en 2CH ED (contraste del borde 1,08, por debajo del cuartil
   inferior de train + validation, 1,26) → "Comparar las tres" entradas.
3. **Segmentar** → "Segmentar los 4 cuadros": los Dice de 2CH (0,83 y 0,83) son los más bajos;
   activar el mapa de errores.
4. **Simpson y FE** → ED experto / ES U-Net: −23,5 pp (el VFS pasa de 45,8 a 69,3 mL);
   ED U-Net / ES experto: +4,1 pp; ambas: −17,2 pp. El error viene de la sístole. Cambiar a altura
   común.
5. Repetir con **patient0246** para mostrar compensación: sólo ED +5,3 pp, sólo ES −6,6 pp,
   ambas −0,5 pp.
6. **Resultados** → "Comparar con el CSV": coincide.

## Limitaciones

- Los pacientes de test con `nlm_clahe` no tienen CSV de referencia: esa variante sólo se evaluó en
  validación. El widget lo explica en vez de comparar.
- El diagnóstico de ruido de los 4 cuadros tarda ~4 s (estima la autocorrelación de cada cuadro).
- La máscara experta se muestra completa, aunque en algunos cuadros sale del sector (Parte 1.5).
