# CAMUS · Reproducción de las partes 3 a 5

El análisis cuantifica el efecto de la segmentación automática de la cavidad ventricular
izquierda sobre la fracción de eyección (FE) al final de la diástole (ED), al final de la
sístole (ES) y en ambas fases.

**Ejecución del widget.** El [inicio rápido del README](README.md) permite ejecutar el modelo
en CPU con los pesos incluidos. Los resultados originales están en [parte 3](resultados/parte3/resumen.md),
[parte 4](resultados/parte4/resumen.md) y [parte 5](resultados/parte5/resumen.md).

**Reproducción del entrenamiento.** Las secciones 1 a 6 describen una nueva ejecución.
Se recomienda un clon independiente, ya que la validación escribe pesos y resultados.
Los comandos locales se ejecutan desde la raíz del repositorio en PowerShell.

## 1 · Instalación en Windows

Requisitos: [Git](https://git-scm.com/download/win) y [Pixi](https://pixi.sh/latest/installation/).
Pixi gestiona Python y las dependencias locales. El entrenamiento en GPU se realiza en Colab.

```powershell
git clone https://github.com/tcobian831/TP-FINAL-PAIBB.git CAMUS-reproduccion
cd CAMUS-reproduccion
$env:PYTHONUTF8 = '1'
pixi install
```

## 2 · Datos y control inicial

```powershell
pixi run descargar
pixi run exportar
pixi run verificar
pixi run test
pixi run preparar-entradas --particion train validation
pixi run python scripts/tp345.py paquete
```

La descarga de CAMUS `ed_es` se verifica mediante SHA-256. La partición original asigna
400 pacientes a entrenamiento, 50 a validación y 50 a prueba, con cuatro cuadros por paciente.
Los archivos de prueba se exportan para verificar su integridad y quedan fuera del entrenamiento.

El paquete `data/colab345.zip` incluye las cuatro cachés de entrenamiento y validación,
las 200 máscaras de validación en resolución original, el código y la configuración.
El archivo `data/paquete.txt` permite verificar posteriormente la correspondencia de los pesos.

## 3 · Entrenamiento opcional en Colab

1. **Datos.** El archivo `colab345.zip` se almacena sin extraer en `Mi unidad/PAIBB345/` de Google Drive.
2. **Entorno.** El [notebook](notebooks/CAMUS_345.ipynb) se ejecuta en [Colab](https://colab.research.google.com/)
   con GPU T4 y acceso a Drive. Las celdas se ejecutan en orden.
3. **Piloto.** Se comprueba la capacidad de sobreajuste sobre ocho cuadros a 256 px.
   Si el Dice no alcanza 0,90 en 150 pasos, el proceso se detiene. El modelo piloto se descarta.
4. **Entrenamiento.** Primero se entrena `base` y luego `nlm_clahe`. Cada variante utiliza
   Adam, tasa de aprendizaje de 0,001, 30 épocas, lotes de ocho, semilla 42, el mismo orden
   de lotes y sin aumento de datos. La [U-Net adaptada del TP3](https://github.com/valvareztaboada-art/PAIB_TP3_AlvarezTaboada_Cobian/blob/96aeff9/src/tp3/dl/unet.py)
   tiene cuatro niveles (16, 32, 64 y 128 canales), conexiones de salto y un logit por píxel.
   La pérdida es ½ BCE con logits + ½ (1 − Dice suave). Se conserva la época con mayor
   Dice medio de validación a resolución original con umbral 0,50 y sin posprocesamiento.
5. **Reanudación.** Tras una interrupción, la ejecución de las celdas recupera el último
   estado completo de cada variante, incluido el optimizador, desde la carpeta de la corrida.
   Los cambios de código o datos requieren regenerar el paquete.
6. **Salida.** La última celda genera `Mi unidad/PAIBB345/pesos345.zip`. La validación local
   requiere una copia sin extraer en `data/pesos345.zip`. Incluye pesos, curvas,
   parámetros, piloto y versiones.

## 4 · Control geométrico con contornos expertos

Esta etapa puede ejecutarse en paralelo con el entrenamiento.

```powershell
pixi run python scripts/tp345.py desarrollo
```

En `resultados/parte4/`, los controles visuales de `patient0039`, `patient0398` y
`patient0337` muestran el cierre mitral en verde, el eje largo en rojo y los 20 diámetros
en amarillo. Los archivos `control.csv` y `expertos_train.csv` documentan los resultados.
El cálculo utiliza espaciado físico en mm y la etiqueta 1 para la cavidad.

Se toma el mayor contorno externo por área y se aproxima mediante un polígono. Se busca el tramo más extenso en proyección vertical del 30 % derecho con pendiente predominantemente vertical. El punto medio y el punto más lejano del contorno definen el eje. Es una heurística para esta orientación. Una base inclinada o fragmentada puede producir errores. Los componentes aislados afectan al Dice cuando se omite el posprocesamiento. La geometría toma el contorno externo dominante en ambos orígenes. Un corte sin segmento interno que atraviese el eje invalida esa vista y se documenta.

En cada fase se calcula V [mL] = π · h · Σ(aᵢ bᵢ) / 4000. La altura h y los diámetros aᵢ y bᵢ se expresan en mm. Los diámetros se miden en las posiciones relativas (i + 0,5)/20 para i = 0,…,19. FE = 100(1 − VFS/VFD). Se rechazan volúmenes no finitos, no positivos o VFS ≥ VFD. La referencia es siempre el recálculo experto con la convención correspondiente.

- **Por fase**. h = máx(L2CH, L4CH)/20 en esa fase. Sustituir ED mantiene el VFS exactamente fijo y viceversa. Es el análisis de atribución original.
- **Altura común** (columnas con prefijo `comun_`). Se usa la mayor de las cuatro longitudes de cada combinación, dividida por 20. La altura se cancela en la FE. Es la convención de altura del [notebook CAMUS](https://huggingface.co/datasets/MedOtter/CAMUS/blob/main/source_metadata/jupyter/script_camus_ef.ipynb). Aquí se conservan cortes centrados, intersecciones interpoladas y volúmenes sin redondear. Por eso no se espera identidad exacta. Un cambio de altura puede modificar ambos volúmenes.

**Control en entrenamiento.** Hubo 397/400 casos válidos. Frente al campo ef, sesgo y MAE fueron +7,72 y 7,72 pp por fase, frente a −0,05 y 0,81 pp con altura común. Fallaron patient0124, patient0170 y patient0183 por cortes fuera de la cavidad. La diferencia sistemática se observa incluso con contornos expertos y depende de la convención de altura.

## 5 · Selección en validación

Esta etapa requiere `data/pesos345.zip` y `data/paquete.txt` de la misma corrida.

```powershell
pixi run python scripts/tp345.py validar
```

El programa extrae los pesos y verifica la huella del paquete. Sobre los 200 cuadros
de validación, restaura las probabilidades a la resolución original y evalúa doce
configuraciones: dos modelos, tres umbrales (0,40, 0,50 y 0,60) y dos opciones de
posprocesamiento (con o sin retención del mayor componente conexo de ocho vecinos).

Entre las alternativas a menos de 0,001 del máximo Dice medio, se priorizan en orden
`base`, ausencia de posprocesamiento, umbral 0,50 y mayor Dice. El umbral elegido es
común a las vistas y fases. La selección se registra en `modelos/elegido.json`.

En `resultados/parte3/`, `comparacion.csv` contiene las doce alternativas,
`barrido_cuadros.csv` contiene 2400 filas y `dice_validacion.csv` contiene 400.
Una segunda inferencia desde PNG verifica la concordancia con las entradas precalculadas.
Las superposiciones, los errores y los estados se guardan en `resultados/parte4/validacion/`.

## 6 · Evaluación final e interpretación

El repositorio ya incluye [los resultados originales](resultados/parte5/).
El programa impide repetir la evaluación si existe `resultados/parte5/resumen.json`.
Para una reproducción independiente, en el clon de trabajo y tras completar la validación,
el siguiente bloque conserva los resultados originales en una carpeta separada y ejecuta la prueba
una sola vez. La carpeta de respaldo debe estar libre.

```powershell
if (Test-Path 'resultados/parte5_original') { throw 'Ya existe el respaldo de la evaluación original.' }
if (Test-Path 'resultados/parte5/resumen.json') {
    Move-Item 'resultados/parte5' 'resultados/parte5_original' -ErrorAction Stop
}
pixi run python scripts/tp345.py congelar
if ($LASTEXITCODE -ne 0) { throw 'Error al registrar la configuración.' }
pixi run python scripts/tp345.py test
```

El primer comando de evaluación registra las huellas del código, modelo, configuración y
controles. El segundo verifica su integridad y evalúa únicamente la red seleccionada.
Se esperan 200 filas en `cuadros.csv` y 50 en `pacientes.csv`. La advertencia de fase
de `patient0217` en 2CH se conserva sin exclusión retrospectiva. La unidad estadística
es el paciente.

| Columna | ED | ES |
|---|---|---|
| FE_ref | experta | experta |
| FE_ED | automática | experta |
| FE_ES | experta | automática |
| FE_ambas | automática | automática |

Los volúmenes se expresan en mL, la FE en porcentaje y sus errores en puntos porcentuales.
El error es la estimación menos la referencia. `resumen.json` y `comun_resumen.json`
informan los casos válidos por combinación. La comparación pareada exige las cuatro FE válidas
para la convención correspondiente. La diferencia `delta_abs = |error_ED| − |error_ES|`
es positiva si predomina el error diastólico. El IC del 95 % de su media se estima mediante
10 000 remuestreos por paciente.

En `errores.png`, cada punto representa un paciente y el color indica el error conjunto.
Los rombos identifican errores aislados de signo opuesto cuyo error absoluto conjunto
es inferior al mayor de ambos errores absolutos. Con altura por fase se observó compensación
en 31/44 casos (70,5 %). En 12/44 (27,3 %) el error absoluto conjunto fue menor que ambos
errores absolutos aislados. Por ejemplo, los pares VFD/VFS de 120/50 y 132/55 mL producen
la misma FE de 58,33 %.

La [comparación metodológica](resultados/parte5/comparacion.md) contextualiza los resultados
frente a [Leclerc et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30802851/). Una única partición,
una semilla y las exclusiones geométricas limitan la generalización.

## 7 · Pesos y resultados

El repositorio incluye `modelos/base.pt` y `modelos/nlm_clahe.pt`. La selección se registra
en `modelos/elegido.json`. El widget funciona con los datos exportados y los archivos del
repositorio. El archivo `data/resultados_345.zip` se genera al completar una evaluación.

## 8 · Integración con el widget de Napari

Ejemplo de inferencia desde la raíz del repositorio con el entorno de Pixi activo.

```python
import sys
sys.path.insert(0, "src")

from camus import estudio
modelo, cfg = estudio.cargar()
f, filas, cuadros = estudio.paciente("test", "patient0231", modelo, cfg)
clave = estudio.COMB  # ref, ED, ES, ambas -> (origen_ED, origen_ES)
for k, (ed, es) in clave.items():
    print(k, f["VFD_"+ed], f["VFS_"+es], f["FE_"+k], f["estado_"+k])
q = cuadros["2CH", "ED"]
g = q["geo_auto"]
if g is not None:
    eje_yx = (g["eje"]/g["escala"])[:, ::-1]
    cortes_yx = (g["cortes"]/g["escala"])[:, :, ::-1]
else:
    print(q["estado_auto"])
```

La imagen se presenta como capa de intensidad y las máscaras expertas o automáticas
como capas de etiquetas enteras. La geometría procede de `geo_exp` o `geo_auto`.
Para altura común se utilizan `comun_VFD_<k>`, `comun_VFS_<k>`, `comun_FE_<k>` y
`comun_estado_<k>`. Ante una falla se indica el motivo y se omite el valor ausente.
Los selectores reutilizan la inferencia del paciente. La concordancia se verifica con
`resultados/parte4/validacion/pacientes.csv` o `resultados/parte5/pacientes.csv`.
