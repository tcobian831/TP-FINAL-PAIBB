"""Ventana del TP final: visor de Napari con un panel de 5 solapas y un informe de texto.

    Datos           partición y paciente; los 4 cuadros con la máscara experta
    Preproceso      diagnóstico de ruido (sector, ROIs, medidas) y entrada de la red
    Segmentar       U-Net en CPU: probabilidad, cavidad automática, errores y Dice
    Simpson y FE    origen de contornos por fase, convención de altura, eje y cortes, VFD/VFS/FE
    Resultados      comparación con los CSV, CSV acumulativo, captura

Las solapas siguen las etapas obligatorias de la consigna. Cada operación escribe en el informe
lo que hizo, con parámetros y resultados.
"""

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import preproceso, rutas
from . import capas
from .sesion import CUADROS, NOMBRE_COMBINACION, PACIENTES_DEMO, Sesion

ORIGENES = [("experto", "exp"), ("U-Net", "auto")]
ALTURAS = [("por fase (plan)", False), ("común (notebook CAMUS)", True)]
CONFIGS_ENTRADA = [("base", "base"), ("nlm_clahe", "nlm_clahe"), ("clahe (descartada)", "clahe")]
MEDIDAS_RUIDO = [
    ("contraste_borde", "Contraste del borde endocárdico", "{:.2f}"),
    ("auc_cav_mio", "AUC cavidad vs miocardio", "{:.3f}"),
    ("cnr_cav_mio", "CNR cavidad-miocardio", "{:.2f}"),
    ("cavidad_sigma_mad", "σ robusto en cavidad (MAD)", "{:.1f}"),
    ("cavidad_media", "Media de la cavidad", "{:.1f}"),
    ("miocardio_media", "Media del miocardio", "{:.1f}"),
    ("sigma_wavelet", "σ por wavelet HH1 (supone ruido blanco)", "{:.2f}"),
    ("correlacion_x_px", "Grano de speckle en x (px)", "{:.2f}"),
    ("correlacion_y_px", "Grano de speckle en y (px)", "{:.2f}"),
]


def _fmt(x, f="{:.1f}"):
    return "—" if x is None or not np.isfinite(x) else f.format(x).replace(".", ",")


def _precargar_fuentes_vispy():
    """Carga OpenSans desde bytes: evita rutas incompatibles con FreeType en Windows (como en el TP3)."""
    from io import BytesIO

    from freetype import FT_FACE_FLAG_SCALABLE, Face
    from vispy.util.fonts import _freetype
    from vispy.util.fonts._vispy_fonts import _get_vispy_font_filename

    for negrita, cursiva in ((False, False), (True, False), (False, True), (True, True)):
        ruta = Path(_get_vispy_font_filename("OpenSans", negrita, cursiva))
        fuente = Face(BytesIO(ruta.read_bytes()))
        if fuente.face_flags & FT_FACE_FLAG_SCALABLE:
            _freetype._font_dict[f"OpenSans-{negrita}-{cursiva}"] = fuente


def crear_ventana(show=True):
    """Devuelve (viewer, panel). No llama a napari.run()."""
    if sys.platform == "win32":
        try:
            _precargar_fuentes_vispy()
        except Exception as e:  # noqa: BLE001  sólo afecta al texto de las capas
            print(f"Aviso: no se pudieron precargar las fuentes de vispy ({e}).")
    import napari
    from qtpy.QtCore import Qt

    viewer = napari.Viewer(title="PAIByB · TP final · FE en CAMUS · Alvarez Taboada / Cobián", show=show)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "mm"
    panel = PanelTP(viewer)
    viewer.window.add_dock_widget(panel, area="right", name="TP final")
    dock = viewer.window.add_dock_widget(panel.informe, area="bottom", name="Informe")
    dock.setAllowedAreas(Qt.BottomDockWidgetArea)
    return viewer, panel


def _qt():
    from qtpy import QtWidgets
    return QtWidgets


class PanelTP(_qt().QWidget):
    def __init__(self, viewer):
        QtW = _qt()
        super().__init__()
        self.viewer = viewer
        self.sesion = Sesion()
        self.celdas = None
        self.resultado_actual = None
        self.informe = QtW.QPlainTextEdit()
        self.informe.setReadOnly(True)
        self.informe.setMinimumHeight(140)
        self.informe.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")

        solapas = QtW.QTabWidget()
        solapas.addTab(self._solapa_datos(), "Datos")
        solapas.addTab(self._solapa_preproceso(), "Preproceso")
        solapas.addTab(self._solapa_segmentar(), "Segmentar")
        solapas.addTab(self._solapa_simpson(), "Simpson y FE")
        solapas.addTab(self._solapa_resultados(), "Resultados")
        self.solapas = solapas
        disposicion = QtW.QVBoxLayout(self)
        disposicion.addWidget(solapas)
        self.setMinimumWidth(360)
        self.escribir("Elegí una partición y un paciente en la solapa Datos y presioná «Cargar paciente».")

    # ================================================================== utilidades
    def escribir(self, texto, titulo=None):
        if titulo:
            self.informe.appendPlainText(f"\n── {titulo} " + "─" * max(0, 60 - len(titulo)))
        self.informe.appendPlainText(texto)
        self.informe.verticalScrollBar().setValue(self.informe.verticalScrollBar().maximum())

    def _accion(self, funcion):
        """Ejecuta una acción del panel y manda cualquier error al informe en vez de romper la ventana."""
        def envoltura(*_):
            from qtpy.QtCore import Qt
            from qtpy.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                funcion()
            except Exception as e:  # noqa: BLE001
                self.escribir(f"No se pudo completar: {e}", "Error")
                traceback.print_exc()
            finally:
                QApplication.restoreOverrideCursor()
        return envoltura

    def _boton(self, texto, funcion, tooltip=None):
        b = _qt().QPushButton(texto)
        b.clicked.connect(self._accion(funcion))
        if tooltip:
            b.setToolTip(tooltip)
        return b

    def _combo(self, opciones):
        c = _qt().QComboBox()
        for texto, valor in opciones:
            c.addItem(texto, valor)
        return c

    def _grupo(self, titulo, *widgets):
        QtW = _qt()
        g = QtW.QGroupBox(titulo)
        lay = QtW.QVBoxLayout(g)
        for w in widgets:
            if isinstance(w, QtW.QLayout):
                lay.addLayout(w)
            else:
                lay.addWidget(w)
        return g

    def _pagina(self, *grupos):
        QtW = _qt()
        contenido = QtW.QWidget()
        lay = QtW.QVBoxLayout(contenido)
        for g in grupos:
            lay.addWidget(g)
        lay.addStretch(1)
        area = QtW.QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(contenido)
        return area

    def _nota(self, texto):
        lbl = _qt().QLabel(texto)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: gray;")
        return lbl

    def _requiere_paciente(self):
        if self.sesion.cuadros is None:
            raise RuntimeError("primero cargá un paciente (solapa Datos)")

    # ================================================================== Datos
    def _solapa_datos(self):
        QtW = _qt()
        self.combo_particion = self._combo([("validation", "validation"), ("test", "test"), ("train", "train")])
        self.combo_paciente = QtW.QComboBox()
        self.combo_paciente.setEditable(True)
        self.combo_paciente.setInsertPolicy(QtW.QComboBox.NoInsert)
        self.combo_particion.currentIndexChanged.connect(self._llenar_pacientes)
        self._llenar_pacientes()
        self.etiqueta_paciente = QtW.QLabel("")
        self.etiqueta_paciente.setWordWrap(True)

        formulario = QtW.QFormLayout()
        formulario.addRow("Partición", self.combo_particion)
        formulario.addRow("Paciente", self.combo_paciente)

        rapidos = QtW.QVBoxLayout()
        try:
            desarrollo = json.loads((rutas.CONFIG / "pacientes_desarrollo.json").read_text(encoding="utf-8"))
            for calidad, pid in desarrollo["pacientes"].items():
                rapidos.addWidget(self._boton(f"{pid} · desarrollo, calidad {calidad}",
                                              lambda p=pid, part=desarrollo["particion"]: self.cargar(part, p)))
        except FileNotFoundError:
            pass
        for texto, (part, pid) in PACIENTES_DEMO.items():
            rapidos.addWidget(self._boton(texto, lambda part=part, pid=pid: self.cargar(part, pid)))

        return self._pagina(
            self._grupo("Paciente", formulario,
                        self._boton("Cargar paciente", lambda: self.cargar(
                            self.combo_particion.currentData(), self.combo_paciente.currentText().strip())),
                        self.etiqueta_paciente),
            self._grupo("Accesos rápidos", rapidos),
            self._grupo("Qué se muestra", self._nota(
                "Los 4 cuadros del paciente en una grilla: filas 2CH / 4CH, columnas ED / ES, en mm "
                "(espaciado 0,308 mm). La máscara experta tiene cavidad del VI (azul), miocardio (naranja) "
                "y aurícula izquierda (verde agua). El ápex queda a la izquierda de cada cuadro.")),
        )

    def _llenar_pacientes(self):
        self.combo_paciente.clear()
        self.combo_paciente.addItems(self.sesion.pacientes(self.combo_particion.currentData()))

    def cargar(self, particion, paciente):
        self.sesion.cargar_paciente(particion, paciente)
        # sincronizar los combos si se cargó desde un acceso rápido
        i = self.combo_particion.findData(particion)
        if i >= 0 and self.combo_particion.currentIndex() != i:
            self.combo_particion.setCurrentIndex(i)
        self.combo_paciente.setCurrentText(paciente)
        self.viewer.layers.clear()
        self.celdas = capas.disposicion(self.sesion)
        for clave in CUADROS:
            v, f = clave
            q, celda = self.sesion.cuadros[clave], self.celdas[clave]
            capas.imagen(self.viewer, f"{v} {f} · ecografía", q["imagen"], celda, contrast_limits=(0, 255))
            capas.etiquetas(self.viewer, f"{v} {f} · máscara experta", q["mascara"], celda,
                            capas.COLORES_EXPERTO, opacity=0.35)
        info = self.sesion.info_paciente()
        texto = (f"{paciente} ({particion}) · {info['sexo']}, {info['edad']} años · FE publicada "
                 f"{_fmt(info['ef_publicada'], '{:.0f}')} %\ncalidad 2CH {info['calidad'].get('2CH')} · "
                 f"4CH {info['calidad'].get('4CH')}")
        if info["avisos"]:
            texto += "\nAvisos del dataset: " + "; ".join(info["avisos"])
        self.etiqueta_paciente.setText(texto)
        tamanos = ", ".join(f"{v} {f} {q['imagen'].shape[1]}×{q['imagen'].shape[0]} px"
                            for (v, f), q in self.sesion.cuadros.items())
        self.escribir(f"{texto}\nCuadros: {tamanos}.", f"Paciente {paciente}")
        for combo in (self.combo_ed, self.combo_es):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.actualizar_simpson()
        self.viewer.reset_view()

    # ================================================================== Preproceso
    def _solapa_preproceso(self):
        self.combo_cuadro = self._combo([(f"{v} {f}", f"{v} {f}") for v, f in CUADROS] + [("los 4", "los 4")])
        self.combo_entrada = self._combo(CONFIGS_ENTRADA)
        return self._pagina(
            self._grupo("Diagnóstico de ruido (Parte 1.5)",
                        self._combo_fila("Cuadro", self.combo_cuadro),
                        self._boton("Diagnosticar ruido", lambda: self.diagnosticar(self.combo_cuadro.currentData())),
                        self._nota("Agrega el sector de adquisición y las ROIs de cavidad (azul) y miocardio "
                                   "(naranja) que salen de la máscara experta, recortadas al sector y erosionadas "
                                   "3 px. El informe compara cada medida con su mediana [Q1, Q3] en train + "
                                   "validation.")),
            self._grupo("Entrada de la red (Parte 2)",
                        self._combo_fila("Configuración", self.combo_entrada),
                        self._boton("Ver entrada de la red", lambda: self.ver_entrada(self.combo_entrada.currentData())),
                        self._boton("Comparar las tres", self._comparar_entradas),
                        self._nota("Imagen redimensionada a 256 px (lado mayor) y, en nlm_clahe, filtrada con NLM "
                                   "(σ fijo 16,31) y CLAHE; se muestra llevada de nuevo a la grilla original para "
                                   "superponerla. El modelo elegido es base: nlm_clahe mejoró la imagen pero no "
                                   "el Dice de validación (0,920 frente a 0,927).")),
        )

    def _combo_fila(self, texto, combo):
        QtW = _qt()
        fila = QtW.QHBoxLayout()
        fila.addWidget(QtW.QLabel(texto))
        fila.addWidget(combo, 1)
        return fila

    def diagnosticar(self, cuadro):
        self._requiere_paciente()
        claves = CUADROS if cuadro == "los 4" else [tuple(cuadro.split())]
        lineas = []
        for clave in claves:
            v, f = clave
            d = self.sesion.diagnostico_ruido(v, f)
            celda = self.celdas[clave]
            capas.etiquetas(self.viewer, f"{v} {f} · sector", d["sector"].astype(np.uint8), celda,
                            {0: "transparent", 1: "white", None: "transparent"}, contorno=1)
            capas.etiquetas(self.viewer, f"{v} {f} · ROIs ruido", d["rois"], celda, capas.COLORES_ROIS, opacity=0.6)
            lineas.append(f"{v} {f}")
            for col, nombre, formato in MEDIDAS_RUIDO:
                ref = d["referencia"].get(col)
                ref_txt = (f"   (train+val: {_fmt(ref[1], formato)} [{_fmt(ref[0], formato)}, {_fmt(ref[2], formato)}])"
                           if ref else "")
                lineas.append(f"  {nombre:<40} {_fmt(d['medidas'][col], formato):>7}{ref_txt}")
        lineas.append("El speckle está correlacionado (grano de varios px): por eso σ por wavelet sale mucho menor "
                      "que el σ medido en la cavidad.")
        self.escribir("\n".join(lineas), "Diagnóstico de ruido")

    def ver_entrada(self, config):
        self._requiere_paciente()
        for clave in CUADROS:
            v, f = clave
            e = self.sesion.entrada_red(v, f, config)
            capas.imagen(self.viewer, f"{v} {f} · entrada {config}", e["original"], self.celdas[clave],
                         contrast_limits=(0, 1), colormap="gray")
        t = self.sesion.entrada_red(*CUADROS[0], config)["transformacion"]
        p = preproceso.parametros(config)
        self.escribir(f"Configuración {config}: {json.dumps(p, ensure_ascii=False)}\n"
                      f"Ejemplo 2CH ED: {t['ancho_original']}×{t['alto_original']} px → "
                      f"{t['ancho_redimensionado']}×{t['alto_redimensionado']} px + relleno "
                      f"izq/der {t['relleno_izquierda']}/{t['relleno_derecha']}, arriba/abajo "
                      f"{t['relleno_arriba']}/{t['relleno_abajo']} → 256×256.", f"Entrada de la red · {config}")

    def _comparar_entradas(self):
        for _, config in CONFIGS_ENTRADA:
            self.ver_entrada(config)
        self.escribir("Se agregaron las tres entradas: encendé o apagá las capas «entrada …» para compararlas. "
                      "CLAHE sola amplifica el speckle; NLM + CLAHE lo reduce antes de realzar.")

    # ================================================================== Segmentar
    def _solapa_segmentar(self):
        QtW = _qt()
        self.combo_modelo = self._combo([("base (elegido en validación)", "base"), ("nlm_clahe", "nlm_clahe")])
        self.check_prob = QtW.QCheckBox("probabilidad U-Net")
        self.check_mascara = QtW.QCheckBox("cavidad U-Net (contorno amarillo)")
        self.check_errores = QtW.QCheckBox("errores vs experto (verde acierto, rojo sobra, azul falta)")
        self.check_mascara.setChecked(True)
        for check in (self.check_prob, self.check_mascara, self.check_errores):
            check.toggled.connect(self._visibilidad_segmentacion)
        self.etiqueta_dice = QtW.QLabel("")
        self.etiqueta_dice.setWordWrap(True)
        return self._pagina(
            self._grupo("U-Net (Parte 3)", self._combo_fila("Modelo", self.combo_modelo),
                        self._boton("Segmentar los 4 cuadros", self.segmentar,
                                    "Corre la U-Net en CPU y calcula Simpson con los contornos automáticos"),
                        self.etiqueta_dice),
            self._grupo("Mostrar", self.check_prob, self.check_mascara, self.check_errores),
            self._grupo("Cómo se segmenta", self._nota(
                "Preprocesamiento de la configuración del modelo → U-Net (16/32/64/128 canales) → sigmoide → "
                "quitar relleno → probabilidades a la grilla original (bilineal) → umbral. El Dice se mide en la "
                "grilla original contra la cavidad experta.")),
        )

    def segmentar(self):
        self._requiere_paciente()
        nombre = self.combo_modelo.currentData()
        dice = self.sesion.segmentar(nombre)
        cfg = self.sesion.cfg
        for clave in CUADROS:
            v, f = clave
            celda, q = self.celdas[clave], self.sesion.cuadros[clave]
            capas.imagen(self.viewer, f"{v} {f} · probabilidad U-Net", self.sesion.probabilidades[clave], celda,
                         contrast_limits=(0, 1), colormap="magma", opacity=0.6, blending="additive")
            capas.etiquetas(self.viewer, f"{v} {f} · cavidad U-Net", q["auto"].astype(np.uint8), celda,
                            capas.COLOR_UNET, contorno=2, opacity=1.0)
            capas.etiquetas(self.viewer, f"{v} {f} · errores", self.sesion.mapa_errores(v, f), celda,
                            capas.COLORES_ERRORES, opacity=0.55)
        self._visibilidad_segmentacion()
        medio = float(np.mean(list(dice.values())))
        texto = " · ".join(f"{v} {f} {_fmt(d, '{:.3f}')}" for (v, f), d in dice.items())
        self.etiqueta_dice.setText(f"Dice: {texto}\nmedio {_fmt(medio, '{:.3f}')}")
        self.escribir(f"Modelo {nombre} (época {cfg['epoca']}, umbral {cfg['umbral']}, componente mayor "
                      f"{'sí' if cfg['mayor'] else 'no'}, pesos {cfg['sha256'][:12]}) · "
                      f"{self.sesion.tiempo_segmentacion:.2f} s en CPU\nDice por cuadro: {texto} · medio "
                      f"{_fmt(medio, '{:.3f}')}", f"Segmentación U-Net · {self.sesion.paciente}")
        self.actualizar_simpson()

    def _visibilidad_segmentacion(self, *_):
        for capa in self.viewer.layers:
            if capa.name.endswith("probabilidad U-Net"):
                capa.visible = self.check_prob.isChecked()
            elif capa.name.endswith("cavidad U-Net"):
                capa.visible = self.check_mascara.isChecked()
            elif capa.name.endswith("· errores"):
                capa.visible = self.check_errores.isChecked()

    # ================================================================== Simpson y FE
    def _solapa_simpson(self):
        QtW = _qt()
        self.combo_ed = self._combo(ORIGENES)
        self.combo_es = self._combo(ORIGENES)
        self.combo_altura = self._combo(ALTURAS)
        self.check_geometria = QtW.QCheckBox("mostrar eje, cierre mitral y 20 cortes")
        self.check_geometria.setChecked(True)
        for w in (self.combo_ed, self.combo_es, self.combo_altura):
            w.currentIndexChanged.connect(self._accion(self.actualizar_simpson))
        self.check_geometria.toggled.connect(self._accion(self.actualizar_simpson))

        formulario = QtW.QFormLayout()
        formulario.addRow("Origen en ED (diástole)", self.combo_ed)
        formulario.addRow("Origen en ES (sístole)", self.combo_es)
        formulario.addRow("Altura de los discos", self.combo_altura)

        self.tabla = QtW.QTableWidget(3, 3)
        self.tabla.setHorizontalHeaderLabels(["Referencia\n(experto/experto)", "Selección", "Error"])
        self.tabla.setVerticalHeaderLabels(["VFD (mL)", "VFS (mL)", "FE (%)"])
        self.tabla.setEditTriggers(QtW.QAbstractItemView.NoEditTriggers)
        self.tabla.horizontalHeader().setSectionResizeMode(QtW.QHeaderView.Stretch)
        self.tabla.setMinimumHeight(130)
        self.etiqueta_simpson = QtW.QLabel("")
        self.etiqueta_simpson.setWordWrap(True)
        return self._pagina(
            self._grupo("Origen de los contornos (Partes 4 y 5)", formulario, self.check_geometria),
            self._grupo("Volúmenes y fracción de eyección", self.tabla, self.etiqueta_simpson),
            self._grupo("Cómo se calcula", self._nota(
                "Simpson biplano: el eje va del punto medio del cierre mitral al ápex; en 20 cortes "
                "perpendiculares se miden los diámetros de 2CH (a) y 4CH (b) y V = π/4 · h · Σ aᵢbᵢ. "
                "Por fase: h = máx(L2CH, L4CH)/20 en cada fase, así sustituir una fase deja la otra fija. "
                "Común: h es la mayor de las 4 longitudes, como el notebook de CAMUS; ahí los mL de la "
                "referencia cambian con cada combinación. FE = 100 · (VFD − VFS) / VFD. Cambiar la selección "
                "no vuelve a correr la red.")),
        )

    def actualizar_simpson(self, *_):
        if self.sesion.cuadros is None:
            return
        ed, es = self.combo_ed.currentData(), self.combo_es.currentData()
        comun = self.combo_altura.currentData()
        if "auto" in (ed, es) and not self.sesion.segmentado:
            for combo in (self.combo_ed, self.combo_es):
                combo.blockSignals(True)
                combo.setCurrentIndex(0)
                combo.blockSignals(False)
            self.escribir("Para usar contornos de la U-Net primero segmentá (solapa Segmentar). "
                          "Se vuelve a experto / experto.", "Simpson")
            ed = es = "exp"
        r = self.sesion.seleccion(ed, es, comun)
        self.resultado_actual = r
        self._llenar_tabla(r)
        self._dibujar_geometria(ed, es)
        modelo = f"U-Net {self.sesion.modelo}" if self.sesion.segmentado else "sin segmentar"
        lineas = [f"{NOMBRE_COMBINACION[k]}: {_fmt(v)} %" for k, v in r["todas"].items()]
        texto = f"{r['nombre']} · altura {'común' if comun else 'por fase'} · {modelo}\n" + " · ".join(lineas)
        if r.get("domina") not in (None, "NA"):
            texto += (f"\nDomina el error de {r['domina']} · "
                      f"{'hay compensación' if r['compensa'] else 'sin compensación'}")
        texto += f"\nFE publicada en CAMUS: {_fmt(r['ef_publicada'], '{:.0f}')} %"
        if r["estado"] != "ok":
            texto += f"\nNo se pudo calcular: {r['estado']}"
        self.etiqueta_simpson.setText(texto)
        self.escribir(f"VFD {_fmt(r['VFD'])} mL · VFS {_fmt(r['VFS'])} mL · FE {_fmt(r['FE'])} % "
                      f"(referencia {_fmt(r['FE_ref'])} %, error {_fmt(r['error_FE'], '{:+.1f}')} pp)"
                      + ("" if r["estado"] == "ok" else f" · {r['estado']}"),
                      f"Simpson · ED {dict((b, a) for a, b in ORIGENES)[ed]} / ES {dict((b, a) for a, b in ORIGENES)[es]}")

    def _llenar_tabla(self, r):
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QTableWidgetItem
        filas = [("VFD", "{:.1f}", "{:+.1f}"), ("VFS", "{:.1f}", "{:+.1f}"), ("FE", "{:.1f}", "{:+.1f} pp")]
        for i, (n, f, fe) in enumerate(filas):
            for j, valor in enumerate([_fmt(r[n + "_ref"], f), _fmt(r[n], f), _fmt(r["error_" + n], fe)]):
                item = QTableWidgetItem(valor)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.tabla.setItem(i, j, item)

    def _dibujar_geometria(self, ed, es):
        for nombre in ("eje", "cortes", "cierre mitral", "rótulos", "fallas"):
            capas.quitar(self.viewer, nombre)
        ejes, cortes, cierres, pos, rotulos, pos_fallas, fallas = [], [], [], [], [], [], []
        nombres = dict((b, a) for a, b in ORIGENES)
        for clave in CUADROS:
            v, f = clave
            origen = ed if f == "ED" else es
            celda = self.celdas[clave]
            dice = self.sesion.cuadros[clave].get("dice") if self.sesion.segmentado else None
            pos.append(celda["translate"])
            rotulos.append(f"{v} {f} · {nombres[origen]}"
                           + (f" · Dice {_fmt(dice, '{:.2f}')}" if dice is not None else ""))
            g, estado = self.sesion.geometria(v, f, origen)
            if g is None:
                alto, _ = celda["tamano_mm"]
                pos_fallas.append((celda["translate"][0] + alto - 6, celda["translate"][1]))
                fallas.append(estado)
                continue
            if self.check_geometria.isChecked():
                ejes.append(capas.a_mundo(g["eje"], celda))
                cierres.append(capas.a_mundo(g["cierre"], celda))
                cortes.extend(capas.a_mundo(c, celda) for c in g["cortes"])
        capas.lineas(self.viewer, "cortes", cortes, "#f2a600", 0.5)
        capas.lineas(self.viewer, "eje", ejes, "#e5322d", 0.9)
        capas.lineas(self.viewer, "cierre mitral", cierres, "#2ca02c", 1.2)
        capas.textos(self.viewer, "rótulos", pos, rotulos, "white", 7)
        capas.textos(self.viewer, "fallas", pos_fallas, fallas, "#ff6b6b", 8)
        self._seleccionar_ecografia()

    def _seleccionar_ecografia(self):
        """Deja activa una capa de imagen (y no la de texto) para que los controles de napari tengan sentido."""
        for capa in self.viewer.layers:
            if capa.name.endswith("· ecografía"):
                self.viewer.layers.selection.active = capa
                return

    # ================================================================== Resultados
    def _solapa_resultados(self):
        return self._pagina(
            self._grupo("Reproducibilidad",
                        self._boton("Comparar con el CSV de resultados", self.comparar),
                        self._nota("Validación: parte4/validacion/pacientes.csv; test: parte5/pacientes.csv; "
                                   "train: parte4/expertos_train.csv (sólo referencia experta). Para nlm_clahe "
                                   "se compara el Dice por cuadro de parte3/dice_validacion.csv.")),
            self._grupo("Registro",
                        self._boton("Guardar la medición en el CSV acumulativo", self.guardar),
                        self._boton("Guardar captura del visor", self.captura),
                        self._boton("Abrir la carpeta de resultados", self._abrir_resultados)),
        )

    def comparar(self):
        self._requiere_paciente()
        c = self.sesion.comparar_csv()
        if c["ok"] is None:
            self.escribir(c["detalle"], "Comparación con CSV")
            return
        lineas = [f"  {n:<16} widget {_fmt(a, '{:.4f}'):>9} · CSV {_fmt(b, '{:.4f}'):>9}  {'✓' if ok else '✗'}"
                  for n, a, b, ok in c["filas"]]
        estado = "coincide" if c["ok"] else "NO coincide"
        self.escribir(f"{c['detalle']}: {estado} (diferencia máxima {c['maximo']:.1e})\n" + "\n".join(lineas),
                      "Comparación con CSV")

    def guardar(self):
        self._requiere_paciente()
        ed, es = self.combo_ed.currentData(), self.combo_es.currentData()
        ident = self.sesion.registrar(ed, es, self.combo_altura.currentData())
        self.escribir(f"Medición agregada a resultados/registro_experimentos.csv (parte 6, experimento {ident}).",
                      "Registro")

    def captura(self):
        self._requiere_paciente()
        carpeta = rutas.resultados("parte6", "capturas")
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta = carpeta / f"{self.sesion.paciente}_{datetime.now():%Y%m%d_%H%M%S}.png"
        self.viewer.screenshot(str(ruta), canvas_only=True)
        self.escribir(f"Captura guardada en {ruta.relative_to(rutas.RAIZ)}", "Captura")

    def _abrir_resultados(self):
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(rutas.RESULTADOS)))
