"""Estado del widget, sin Qt ni Napari: se puede probar sin abrir ventanas.

Una `Sesion` tiene un paciente cargado y, si se segmentó, los resultados de un modelo:

    s = Sesion()
    s.cargar_paciente("validation", "patient0200")   # cuadros + geometría experta
    s.segmentar("base")                              # U-Net en CPU + Simpson automático
    r = s.seleccion("exp", "auto", comun=False)      # sólo ES automática, altura por fase
    r["FE"], r["FE_ref"], r["error_FE"], r["estado"]

Cambiar la selección no vuelve a inferir: `estudio.paciente` ya calculó las cuatro combinaciones
(referencia, sólo ED, sólo ES, ambas) en las dos convenciones de altura.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from .. import calidad, datos, estudio, preproceso, red, registro, rutas

VISTAS = datos.VISTAS
FASES = datos.FASES
CUADROS = [(v, f) for v in VISTAS for f in FASES]
# (origen ED, origen ES) -> nombre de la combinación en estudio.COMB
COMBINACION = {v: k for k, v in estudio.COMB.items()}
NOMBRE_COMBINACION = {"ref": "referencia", "ED": "sólo ED automática",
                      "ES": "sólo ES automática", "ambas": "ambas automáticas"}
MODELOS = {"base": "elegido.json", "nlm_clahe": "nlm_clahe.json"}
CSV_RESULTADOS = {
    "validation": rutas.RESULTADOS / "parte4" / "validacion" / "pacientes.csv",
    "test": rutas.RESULTADOS / "parte5" / "pacientes.csv",
    "train": rutas.RESULTADOS / "parte4" / "expertos_train.csv",
}
PACIENTES_DEMO = {
    "patient0217 · efecto por fase (test)": ("test", "patient0217"),
    "patient0276 · compensación (test)": ("test", "patient0276"),
}


def _nan(x):
    return float(x) if x is not None and np.isfinite(x) else np.nan


class Sesion:
    def __init__(self):
        self.metadatos = datos.leer_metadatos()
        self._modelos = {}
        self.particion = self.paciente = None
        self.cuadros = None        # {(vista, fase): dict de estudio.paciente}
        self.f_exp = None          # resultados sólo expertos
        self.f = None              # resultados con U-Net (None si no se segmentó)
        self.modelo = None         # nombre del modelo usado ("base" / "nlm_clahe")
        self.probabilidades = {}   # {(vista, fase): probabilidad en la grilla original}
        self.tiempo_segmentacion = None

    # ------------------------------------------------------------------ datos
    def pacientes(self, particion):
        return datos.pacientes(particion, self.metadatos)

    def info_paciente(self):
        filas = self.metadatos[(self.metadatos["particion"] == self.particion)
                               & (self.metadatos["patient_id"] == self.paciente)]
        calidad_vista = filas.drop_duplicates("view").set_index("view")["image_quality"].to_dict()
        avisos = [f"{r.view}: fase marcada poco confiable en CAMUS"
                  for r in filas.drop_duplicates("view").itertuples() if not r.cfg_phase_reliable]
        avisos += [f"{r.view}: secuencia original invertida"
                   for r in filas.drop_duplicates("view").itertuples() if r.phase_direction != "forward"]
        fila = filas.iloc[0]
        return {"calidad": calidad_vista, "ef_publicada": float(fila["ef"]), "sexo": fila["sex"],
                "edad": int(fila["age"]), "avisos": avisos}

    def cargar_paciente(self, particion, paciente):
        f, _, cuadros = estudio.paciente(particion, paciente, None, None, self.metadatos)
        self.particion, self.paciente = particion, paciente
        self.cuadros, self.f_exp = cuadros, f
        self.f = self.modelo = self.tiempo_segmentacion = None
        self.probabilidades = {}
        return cuadros

    def espaciado(self, vista, fase):
        fila = self.cuadros[(vista, fase)]["fila"]
        return float(fila["spacing_y"]), float(fila["spacing_x"])

    # ------------------------------------------------------------------ segmentación
    def cargar_modelo(self, nombre):
        if nombre not in self._modelos:
            cfg = json.loads((rutas.MODELOS / MODELOS[nombre]).read_text(encoding="utf-8"))
            self._modelos[nombre] = estudio.cargar(cfg)  # verifica huella y firma de los pesos
        return self._modelos[nombre]

    @torch.inference_mode()
    def _probabilidad(self, modelo, cfg, imagen):
        """Igual que red.predecir, pero devuelve la probabilidad antes del umbral."""
        e = preproceso.preparar(imagen, config=cfg["config"])
        x = torch.from_numpy(e["x"])[None, None]
        p = modelo(x).sigmoid()[0, 0].numpy()
        return preproceso.restaurar_probabilidad(p, e["transformacion"])

    def segmentar(self, nombre="base"):
        if self.cuadros is None:
            raise RuntimeError("Primero cargá un paciente")
        modelo, cfg = self.cargar_modelo(nombre)
        inicio = time.perf_counter()
        f, filas, cuadros = estudio.paciente(self.particion, self.paciente, modelo, cfg, self.metadatos)
        self.tiempo_segmentacion = time.perf_counter() - inicio
        self.probabilidades = {}
        for clave, q in cuadros.items():
            prob = self._probabilidad(modelo, cfg, q["imagen"])
            # Control: la probabilidad umbralizada debe dar exactamente la máscara de estudio.
            if not np.array_equal(red.binaria(prob, cfg["umbral"], cfg["mayor"]), q["auto"]):
                raise RuntimeError(f"La probabilidad de {clave} no reproduce la máscara de la U-Net")
            self.probabilidades[clave] = prob
            q["dice"] = next(r["dice"] for r in filas if (r["view"], r["phase"]) == clave)
        self.cuadros, self.f, self.modelo, self.cfg = cuadros, f, nombre, cfg
        return {clave: q["dice"] for clave, q in cuadros.items()}

    @property
    def segmentado(self):
        return self.f is not None

    def mapa_errores(self, vista, fase):
        """1 = acierto (ambas), 2 = sobra (sólo U-Net), 3 = falta (sólo experto)."""
        q = self.cuadros[(vista, fase)]
        exp, auto = q["exp"], q["auto"]
        mapa = np.zeros(exp.shape, np.uint8)
        mapa[exp & auto] = 1
        mapa[auto & ~exp] = 2
        mapa[exp & ~auto] = 3
        return mapa

    # ------------------------------------------------------------------ Simpson y FE
    def seleccion(self, origen_ed="exp", origen_es="exp", comun=False):
        """Volúmenes y FE de la combinación elegida, con la referencia experta al lado."""
        if "auto" in (origen_ed, origen_es) and not self.segmentado:
            raise RuntimeError("Para usar contornos de la U-Net primero hay que segmentar")
        f = self.f if self.segmentado else self.f_exp
        k = COMBINACION[(origen_ed, origen_es)]
        p = "comun_" if comun else ""

        def vol(n, origen, comb):
            if comun:
                return _nan(f.get(f"comun_{n}_{comb}"))
            return _nan(f.get(f"{n}_{origen}"))

        r = {
            "combinacion": k, "nombre": NOMBRE_COMBINACION[k], "comun": comun,
            "VFD": vol("VFD", origen_ed, k), "VFS": vol("VFS", origen_es, k),
            "FE": _nan(f.get(p + "FE_" + k)), "estado": f.get(p + "estado_" + k, "sin segmentar"),
            "VFD_ref": vol("VFD", "exp", "ref"), "VFS_ref": vol("VFS", "exp", "ref"),
            "FE_ref": _nan(f.get(p + "FE_ref")), "estado_ref": f.get(p + "estado_ref"),
            "ef_publicada": float(f["ef_publicada"]),
        }
        for n in ("VFD", "VFS", "FE"):
            r["error_" + n] = r[n] - r[n + "_ref"]
        r["todas"] = {c: _nan(f.get(p + "FE_" + c)) for c in estudio.COMB if self.segmentado or c == "ref"}
        r["estados"] = {c: f.get(p + "estado_" + c) for c in r["todas"]}
        if self.segmentado:
            r["domina"] = f.get(p + "domina")
            r["compensa"] = f.get(p + "compensa")
        return r

    def geometria(self, vista, fase, origen):
        """Geometría de Simpson de un cuadro (en píxeles, filas/columnas) o el motivo de la falla."""
        q = self.cuadros[(vista, fase)]
        g = q.get("geo_" + origen)
        if g is None:
            return None, q.get("estado_" + origen, "sin segmentar")
        a_px = lambda puntos: (np.asarray(puntos) / g["escala"])[..., ::-1]  # (x, y) mm -> (fila, col) px
        return {"eje": a_px(g["eje"]), "cortes": a_px(g["cortes"]), "cierre": a_px(g["cierre"]),
                "L": g["L"], "diametros": g["d"]}, "ok"

    # ------------------------------------------------------------------ preprocesamiento
    def diagnostico_ruido(self, vista, fase):
        q = self.cuadros[(vista, fase)]
        imagen, mascara = q["imagen"], q["mascara"]
        sector = calidad.mascara_sector(imagen)
        rois = calidad.rois_expertas(mascara, sector)
        medidas = calidad.diagnosticar_cuadro(imagen, mascara, sector, espaciado_mm=self.espaciado(vista, fase)[1])
        capa_rois = np.zeros(imagen.shape, np.uint8)
        capa_rois[rois["cavidad"]] = 1
        capa_rois[rois["miocardio"]] = 2
        return {"sector": sector, "rois": capa_rois, "medidas": medidas,
                "referencia": referencia_ruido()}

    def entrada_red(self, vista, fase, config):
        """Entrada de la U-Net (256 x 256) y la misma imagen llevada a la grilla original."""
        q = self.cuadros[(vista, fase)]
        e = preproceso.preparar(q["imagen"], config=config)
        original = preproceso.restaurar_probabilidad(e["x"], e["transformacion"])
        return {"x256": e["x"], "original": original, "transformacion": e["transformacion"]}

    # ------------------------------------------------------------------ resultados
    def comparar_csv(self, comun=False):
        """Compara las FE del widget con el CSV de las partes 4/5 para el mismo paciente."""
        ruta = CSV_RESULTADOS[self.particion]
        tabla = pd.read_csv(ruta)
        fila = tabla[tabla["patient_id"] == self.paciente]
        if fila.empty:
            return {"ok": None, "detalle": f"{self.paciente} no está en {ruta.relative_to(rutas.RAIZ)}"}
        fila = fila.iloc[0]
        f = self.f if self.segmentado else self.f_exp
        if self.particion == "train" or not self.segmentado:
            claves = ["FE_ref", "comun_FE_ref", "VFD_exp", "VFS_exp"]
        else:
            if fila.get("config") != self.modelo:
                return self._comparar_dice_validacion()
            claves = [p + "FE_" + k for p in ("", "comun_") for k in estudio.COMB] + \
                     ["VFD_exp", "VFS_exp", "VFD_auto", "VFS_auto"]
        filas, maximo = [], 0.0
        for c in claves:
            a, b = _nan(f.get(c)), _nan(fila.get(c))
            igual = (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-6
            if np.isfinite(a) and np.isfinite(b):
                maximo = max(maximo, abs(a - b))
            filas.append((c, a, b, igual))
        return {"ok": all(x[3] for x in filas), "filas": filas, "maximo": maximo,
                "detalle": str(ruta.relative_to(rutas.RAIZ))}

    def _comparar_dice_validacion(self):
        """Modelo sin CSV por paciente (nlm_clahe): compara el Dice por cuadro de la Parte 3."""
        ruta = rutas.RESULTADOS / "parte3" / "dice_validacion.csv"
        tabla = pd.read_csv(ruta)
        tabla = tabla[(tabla["config"] == self.modelo) & (tabla["patient_id"] == self.paciente)]
        if tabla.empty:
            return {"ok": None, "detalle": (
                f"No hay resultados guardados de {self.modelo} para {self.paciente} ({self.particion}). "
                f"La variante {self.modelo} sólo se evaluó en validación: en test se evaluó una única vez el "
                f"modelo elegido (base), para no elegir mirando test. Para comparar con el CSV, segmentá con "
                f"base o elegí un paciente de validación.")}
        filas, maximo = [], 0.0
        for r in tabla.itertuples():
            a = float(self.cuadros[(r.view, r.phase)]["dice"])
            maximo = max(maximo, abs(a - r.dice))
            filas.append((f"dice {r.view} {r.phase}", a, float(r.dice), abs(a - r.dice) < 1e-6))
        return {"ok": all(x[3] for x in filas), "filas": filas, "maximo": maximo,
                "detalle": str(ruta.relative_to(rutas.RAIZ))}

    def registrar(self, origen_ed, origen_es, comun):
        r = self.seleccion(origen_ed, origen_es, comun)
        dice = {f"dice_{v}_{f}": float(q["dice"]) for (v, f), q in self.cuadros.items() if "dice" in q}
        return registro.registrar(
            parte="6", analisis="medicion desde el widget", metodo=r["nombre"],
            parametros={"modelo": self.modelo or "experto", "origen_ED": origen_ed, "origen_ES": origen_es,
                        "altura": "comun" if comun else "por fase"},
            conjunto=f"{self.particion} {self.paciente}", n=4, estadistico="valor",
            metricas={"VFD_ml": r["VFD"], "VFS_ml": r["VFS"], "FE_pct": r["FE"], "FE_ref_pct": r["FE_ref"],
                      "error_FE_pp": r["error_FE"], **dice},
            observaciones=r["estado"])


_REFERENCIA_RUIDO = None


def referencia_ruido():
    """Mediana y cuartiles de las medidas de ruido en train + validation (Parte 1.5)."""
    global _REFERENCIA_RUIDO
    if _REFERENCIA_RUIDO is None:
        ruta = rutas.RESULTADOS / "parte1_5" / "ruido_por_cuadro.csv"
        if not ruta.is_file():
            _REFERENCIA_RUIDO = {}
        else:
            t = pd.read_csv(ruta)
            t = t[t["particion"] != "test"]
            _REFERENCIA_RUIDO = {c: t[c].quantile([0.25, 0.5, 0.75]).tolist()
                                 for c in t.columns if t[c].dtype.kind == "f"}
    return _REFERENCIA_RUIDO
