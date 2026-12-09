"""Parte 2 · Pre-calcula las entradas de la U-Net para las configuraciones del experimento.

Genera data/entradas/{config}/{particion}.npz (ver src/camus/entradas.py) para "base" y
"nlm_clahe" en train, validation y test. Lo que ya está al día (misma huella) se saltea.
Al final comprueba, en algunos cuadros, que el archivo coincide con preproceso.preparar().

Uso:
  pixi run preparar-entradas                       # todo (~3 min)
  pixi run preparar-entradas --config nlm_clahe --particion train
  pixi run preparar-entradas --forzar              # regenerar aunque esté al día
"""

import argparse
import time

import _path  # noqa: F401
import numpy as np
from tqdm import tqdm

from camus import datos, entradas, preproceso, registro, rutas


def comprobar(config, particion, n=5):
    d = entradas.cargar(config, particion)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(d["archivo"]), n, replace=False):
        imagen, mascara = datos.cargar_cuadro(particion, d["patient_id"][i], d["view"][i], d["phase"][i])
        e = preproceso.preparar(imagen, mascara, config)
        assert np.array_equal(np.rint(e["x"] * 255).astype(np.uint8), d["x"][i]), d["archivo"][i]
        assert np.array_equal(e["y"], d["y"][i]), d["archivo"][i]
        t = entradas.transformacion(d, i)
        assert all(t[k] == e["transformacion"][k] for k in t), d["archivo"][i]
    return d


def main():
    general = preproceso.cargar_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=general["experimento"])
    parser.add_argument("--particion", nargs="+", default=list(rutas.PARTICIONES))
    parser.add_argument("--forzar", action="store_true")
    args = parser.parse_args()

    for config in args.config:
        for particion in args.particion:
            destino = entradas.ruta(config, particion)
            if not args.forzar and entradas.esta_al_dia(config, particion):
                print(f"{config}/{particion}: al día ({destino.relative_to(rutas.DATOS)})")
            else:
                inicio = time.perf_counter()
                entradas.generar(config, particion, progreso=tqdm)
                segundos = time.perf_counter() - inicio
                print(f"{config}/{particion}: generado en {segundos:.0f} s "
                      f"({destino.stat().st_size / 1e6:.0f} MB)")
                registro.registrar(
                    parte="2", analisis="entradas pre-calculadas de la U-Net", metodo=config,
                    parametros=preproceso.parametros(config), conjunto=particion,
                    n=int(datos.leer_metadatos(particion).shape[0]), estadistico="total",
                    metricas={"segundos": round(segundos, 1), "mb": round(destino.stat().st_size / 1e6, 1)},
                    observaciones=f"huella {entradas.huella(config)}")
            d = comprobar(config, particion)
            print(f"  comprobado: {len(d['archivo'])} cuadros, huella {d['huella']}, x {d['x'].shape} "
                  f"y {d['y'].shape}, coincide con preproceso.preparar()")


if __name__ == "__main__":
    main()
