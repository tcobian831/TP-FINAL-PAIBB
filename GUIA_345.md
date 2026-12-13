## CAMUS | Guía de ejecución de Tomás y traspaso a Victoria

Objetivo: determinar si al reemplazar los contornos expertos de la cavidad izquierda el error de FE se origina principalmente en ED, en ES o se compensa. El código se agrega a [TP-FINAL-PAIBB](https://github.com/tcobian831/TP-FINAL-PAIBB), revisado en main, commit ccd4af1. Conserva las funciones y parámetros de Victoria. Todos los comandos locales se ejecutan en PowerShell desde la raíz del repo, salvo el clonado inicial. Si algo falla, frená en ese paso.

### 1 · Instalación en Windows

Descargá PAIBB_345.zip en Descargas. Comprobá `git --version` y `pixi --version`. Si faltan, instalá [Git para Windows](https://git-scm.com/download/win) y [Pixi](https://pixi.sh/latest/installation/) y reabrí PowerShell. No hace falta instalar Python ni CUDA en Windows.

```powershell
cd $HOME
git clone https://github.com/tcobian831/TP-FINAL-PAIBB.git
cd TP-FINAL-PAIBB
git switch -c tomas/partes-345
Expand-Archive "$HOME\Downloads\PAIBB_345.zip" -DestinationPath .
git status --short
$env:PYTHONUTF8='1'
pixi install
New-Item -ItemType Directory -Force data\parquet
explorer.exe data\parquet
```

Si el navegador cambió la ruta de Descargas, reemplazá la ruta del ZIP. Si GitHub pide autenticación, iniciá sesión con tu cuenta. Al abrir otra terminal volvé a ejecutar `cd "$HOME\TP-FINAL-PAIBB"` y `$env:PYTHONUTF8='1'`. Usá el directorio de datos por defecto, sin CAMUS_DATOS personalizado. El ZIP se extrae directamente sobre la raíz. Deben quedar scripts/tp345.py y pixi.toml en sus ubicaciones respectivas.

### 2 · Datos y control inicial

Copiá desde [Drive](https://drive.google.com/drive/folders/1Ro7NXH7H-hZJJWMIXAmPkEW3WzEHUEb0) o desde tu descarga previa los siguientes archivos a data/parquet/. Si descargaste un ZIP de Drive, descomprimilo primero.

- train-00000-of-00001.parquet
- validation-00000-of-00001.parquet
- test-00000-of-00001.parquet

```powershell
pixi run exportar
pixi run verificar
pixi run test
pixi run preparar-entradas --particion train validation
pixi run python scripts/tp345.py paquete
```

Usá exportar en lugar del visor antiguo para conservar calidad y metadatos. Esperá SHA-256 correcto, sin errores de verificación (Vicky documentó dos avisos), 35 pruebas en esta revisión y cuatro archivos NPZ. Si el hash difiere, revisá la descarga. No edites el hash. Los 400/50/50 pacientes conservan sus cuatro cuadros. Se exporta test por integridad, pero queda fuera del ZIP de entrenamiento. El paquete lleva las cuatro cachés, las 200 máscaras de validación en tamaño original, configuración y código local. Conservá data/paquete.txt para verificar los pesos al volver.

### 3 · U-Net en Colab

1. Creá **Mi unidad/PAIBB345** en Drive y subí ahí **data/colab345.zip** cerrado. No subas el ZIP de instalación. El notebook espera esa ruta exacta. El código viaja en el ZIP, sin credenciales de GitHub.
2. En [Colab](https://colab.research.google.com/) → Archivo → Subir notebook, elegí notebooks/CAMUS_345.ipynb. En Entorno de ejecución → Cambiar tipo de entorno elegí GPU (T4 es suficiente). Ejecutá las celdas en orden con Mayús+Enter. Autorizá el montaje de tu Drive.
3. Verificá el nombre de la GPU y la integridad de los archivos. El piloto intenta memorizar ocho cuadros. El naranja debe seguir el celeste. Si no llega a 0,90 en 150 pasos se detiene. El piloto usa Dice a 256 px y se descarta. El resto mide en resolución original.
4. Ejecutá base y luego nlm_clahe. Cada una entrena desde cero 30 épocas con Adam, lr 0,001, lotes de 8, semilla 42, igual orden y sin aumentos para aislar el preprocesamiento. Adaptación de [U-Net del TP3](https://github.com/valvareztaboada-art/PAIB_TP3_AlvarezTaboada_Cobian/blob/96aeff9/src/tp3/dl/unet.py), canales 16/32/64/128, conexiones de salto, imagen completa, un logit por píxel. Pérdida = ½ BCE con logits + ½ (1 − Dice suave). Una red por variante, compartida por vistas y fases. Se conserva la época con mayor Dice medio en validación, umbral 0,50 sin limpiar.
5. Si se interrumpe la sesión, reconectá y repetí las celdas. Se restaura el último estado completo por variante de la carpeta corrida_… en Drive, incluido Adam. No borres esa carpeta. Si cambiás los datos o el código, regenerá el paquete y volvé a subirlo. La huella separa corridas.
6. La última celda guarda **Mi unidad/PAIBB345/pesos345.zip**. Descargalo en **data/pesos345.zip** sin extraer. Incluye los dos mejores pesos, curvas, parámetros, piloto y versiones. Nunca importes pesos de terceros.

### 4 · Simpson en la PC, en paralelo con Colab

```powershell
pixi run python scripts/tp345.py desarrollo
explorer.exe resultados\parte4
```

Revisá las cuatro imágenes de cada PNG de patient0039, patient0398 y patient0337. El cierre verde debe coincidir con la base mitral a la derecha, el eje rojo terminar en el ápex a la izquierda y los 20 cortes amarillos quedar dentro del contorno celeste. Revisá control.csv y expertos_train.csv. Si algo difiere, verificá orientación, spacing_x/y en mm y que el positivo sea 1.

Se toma el mayor contorno externo por área y se aproxima mediante un polígono. Se busca el tramo más extenso en proyección vertical del 30 % derecho con pendiente predominantemente vertical. El punto medio y el punto más lejano del contorno definen el eje. Es una heurística para esta orientación. Una base inclinada o fragmentada puede producir errores. Las islas sí afectan al Dice sin limpieza. La geometría toma el contorno externo dominante en ambos orígenes. Un corte sin segmento interno que atraviese el eje invalida esa vista y se documenta.

Para cada fase, V = π · h · Σ(aᵢ bᵢ) / 4000 mL, con diámetros en mm a (i + 0,5)/20 para i = 0,…,19. FE = 100(1 − VFS/VFD). Se rechazan volúmenes no finitos, no positivos o VFS ≥ VFD. La referencia es siempre el recálculo experto con la convención correspondiente.

- **Por fase**, como en el plan. h = máx(L2CH, L4CH)/20 en esa fase. Sustituir ED mantiene el VFS exactamente fijo y viceversa. Es el análisis de atribución original.
- **Altura común**, columnas comun_. Se usa la mayor de las cuatro longitudes de cada combinación, dividida por 20. La altura se cancela en la FE. Es la convención de altura del [notebook CAMUS](https://huggingface.co/datasets/MedOtter/CAMUS/blob/main/source_metadata/jupyter/script_camus_ef.ipynb). Aquí se conservan cortes centrados, intersecciones interpoladas y volúmenes sin redondear. Por eso no se espera identidad exacta. Los mL comunes pueden variar en ambas fases al cambiar la altura.

**Control realizado en train.** Hubo 397/400 casos válidos. Frente al campo ef, sesgo y MAE fueron +7,72 y 7,72 pp por fase, frente a −0,05 y 0,81 pp con altura común. Fallaron patient0124, patient0170 y patient0183 por cortes fuera de la cavidad. No atribuyas la diferencia sistemática al modelo. Mostrá los dos análisis y usá altura común para contextualizar la concordancia con CAMUS. No mezcles las referencias ni elijas la convención mirando test.

### 5 · Selección y control de validación

```powershell
pixi run python scripts/tp345.py validar
explorer.exe resultados\parte3
explorer.exe resultados\parte4\validacion
```

El script extrae pesos y comprueba la huella. En las 200 imágenes restaura las probabilidades antes de aplicar 0,40, 0,50 o 0,60, con y sin componente mayor de 8 vecinos. En comparacion.csv hay 12 alternativas. Dentro de 0,001 del mejor Dice medio se prefiere base, luego sin limpieza, luego 0,50 y finalmente mayor Dice. Se guarda un único umbral para 2CH/4CH y ED/ES. barrido_cuadros.csv tiene 2400 filas y dice_validacion.csv, 400 (200 por variante). Verificá las curvas, la mejor época y modelos/elegido.json. La mejora del contraste con NLM + CLAHE no garantiza mayor Dice.

El segundo recorrido vuelve a inferir desde PNG con las funciones del widget. El código controla que los Dice coincidan con la caché. Revisá superposiciones automáticas, errores, estados y denominadores en parte4/validacion. Si las cavidades se pierden o los ejes fallan sistemáticamente, investigá en desarrollo/validación antes de congelar. Los registros acumulativos se agregan en cada ejecución.

### 6 · Prueba final y lectura de resultados

Después de cerrar todas las decisiones ejecutá una sola vez:

```powershell
pixi run python scripts/tp345.py congelar
pixi run python scripts/tp345.py test
explorer.exe resultados\parte5
```

El primer comando firma código, modelo, configuración y controles. El segundo bloquea cambios y una segunda evaluación completa. Comprobá 200 filas en cuadros.csv y 50 en pacientes.csv. Se evalúa únicamente la red seleccionada. Para las dos variantes usá validación. Dice por vista/fase y por calidad se entrega aparte. El cruce de ruido usa particion y archivo. Las cuatro imágenes de un paciente están relacionadas. No las trates como observaciones independientes para inferencia estadística. Revisá la advertencia de fase de patient0217 2CH sin excluirlo retrospectivamente.

| Columna | ED | ES |
|---|---|---|
| FE_ref | experta | experta |
| FE_ED | automática | experta |
| FE_ES | experta | automática |
| FE_ambas | automática | automática |

Cada error es estimación menos referencia. resumen.json y comun_resumen.json informan válidos por combinación y restringen las comparaciones a quienes tienen las cuatro FE válidas en esa convención. VFD/VFS en mL y FE en puntos porcentuales. delta_abs = |error_ED| − |error_ES|. Positivo indica mayor impacto de ED. El IC 95 % usa 10.000 remuestreos por paciente de la media de esa diferencia. Si incluye cero, evitá afirmar predominio concluyente. Compará los mismos identificadores al contrastar convenciones si los denominadores difieren.

En errores.png cada punto es un paciente. Color = error con ambas fases, rombo = signos aislados opuestos y |error_ambas| menor que el máximo de ambos errores absolutos aislados. Ejemplo de control: 120/50 y 132/55 mL dan 58,33 % en ambos casos. Comparacion metodológica en comparacion.md con [Leclerc et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30802851/). Una sola partición, una semilla y los fallos geométricos limitan la generalización. Si no quedan pareados, informá el fallo y no presentes métricas de FE ni gráficos inexistentes.

### 7 · GitHub y entrega a Vicky

```powershell
git add GUIA_345.md notebooks/CAMUS_345.ipynb scripts/tp345.py scripts/entrenar345.py src/camus/red.py src/camus/simpson.py src/camus/estudio.py tests/test_345.py
git add modelos/*.json resultados/parte3 resultados/parte4 resultados/parte5 resultados/registro_experimentos.csv
git diff --cached --stat
git status --short
git commit -m "CAMUS: U-Net, Simpson biplano y efecto de la segmentación por fase"
git push -u origin tomas/partes-345
```

Antes de confirmar revisá que no haya Parquet, data/, pesos .pt ni ZIP en el commit. En GitHub abrí Compare & pull request, base main, compará cambios y fusioná cuando esté revisado. Si todavía no fusionaste, avisale la rama. Subí **data/para_Vicky345.zip** a la carpeta del TP en Drive. Enviá el texto de **resultados/parte5/para_Vicky.txt** con el link a Drive y la rama o PR. El ZIP contiene pesos, JSON, guía, registro y resultados. El código se obtiene por Git. Para evitar sobrescribir trabajo local, Vicky puede extraer solo modelos/*.pt en modelos/ después de actualizar el repo y generar sus PNG.

### 8 · Interfaz para la parte 6

Desde el paquete del repositorio, con src en el path, una sola carga del modelo en CPU:

```python
from camus import estudio
modelo, cfg = estudio.cargar()
# Reemplazar por un identificador de pacientes.csv
f, filas, cuadros = estudio.paciente("test", "patient0217", modelo, cfg)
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

Mostrar q["imagen"] y q["exp"] o q["auto"] como Labels enteras. Elegir geo_exp o geo_auto según cada selector. Para altura común usar comun_VFD_<k>, comun_VFS_<k>, comun_FE_<k> y comun_estado_<k>. Ante una falla mostrar el motivo y ocultar el valor ausente. Verificar primero en validation contra parte4/validacion/pacientes.csv, luego en los ejemplos de para_Vicky.txt. Cambiar los selectores reutiliza los resultados del paciente sin volver a inferir.
