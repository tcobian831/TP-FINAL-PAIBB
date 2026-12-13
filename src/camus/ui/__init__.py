"""Widget de Napari del TP final (Parte 6).

    sesion.py   lógica sin interfaz: paciente, segmentación, selección de orígenes, ruido, CSV
    capas.py    disposición de los 4 cuadros en el visor y conversión de coordenadas
    ventana.py  ventana: solapas, panel de resultados e informe

El widget no reimplementa ningún cálculo: llama a `estudio`, `preproceso`, `calidad`, `red` y
`simpson`, así que sus números son los mismos que los de los scripts de las partes 1 a 5.
"""
