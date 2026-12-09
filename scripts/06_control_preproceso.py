"""Parte 2 · Control del preprocesamiento: ida y vuelta y superposición antes / después.

1. Ida y vuelta de la máscara experta: original -> 256 (vecino más cercano) -> original
   (bilineal + umbral 0,5), en los 2000 cuadros. El Dice resultante es el techo que impone
   el remuestreo: ninguna segmentación a 256 px puede superarlo. También el error relativo
   de área de la cavidad, que se propaga a los volúmenes.
2. Figura de los pacientes de desarrollo: imagen original con la cavidad, entrada de la red
   (base y CLAHE) con la cavidad redimensionada y el relleno marcado.

Salidas en resultados/parte2/: ida_y_vuelta_por_cuadro.csv, ida_y_vuelta_resumen.csv,
fig_ida_y_vuelta.png, fig_antes_despues.png

Uso:  pixi run control-preproceso
"""

import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from camus import datos, preproceso, registro, rutas

CARPETA = "parte2"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def ida_y_vuelta(metadatos):
    filas = []
    for r in tqdm(metadatos.itertuples(), total=len(metadatos)):
        _, mascara = datos.cargar_cuadro(r.particion, r.patient_id, r.view, r.phase)
        cavidad = datos.cavidad(mascara)
        entrada = preproceso.preparar(np.zeros(mascara.shape, np.uint8), mascara, "base")
        t = entrada["transformacion"]
        vuelta = preproceso.restaurar_mascara(entrada["y"].astype(np.float32), t, 0.5)
        filas.append({
            "particion": r.particion, "archivo": r.archivo, "view": r.view, "phase": r.phase,
            "image_quality": r.image_quality, "escala": t["escala"],
            "dice": preproceso.dice(cavidad, vuelta),
            "error_area_pct": 100 * (vuelta.sum() - cavidad.sum()) / cavidad.sum(),
        })
    return pd.DataFrame(filas)


def figura_ida_y_vuelta(tabla, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.2))
    ejes[0].scatter(tabla["escala"], tabla["dice"], s=5, color="#257de0", linewidths=0)
    ejes[0].set_xlabel("Factor de escala a 256 px")
    ejes[0].set_ylabel("Dice ida y vuelta")
    ejes[0].set_title("Pérdida por remuestreo según cuánto se reduce el cuadro", fontsize=8)
    ejes[1].hist(tabla["error_area_pct"], bins=40, color="#257de0")
    ejes[1].axvline(0, color="#555555", linewidth=0.8)
    ejes[1].set_xlabel("Error de área de la cavidad (%)")
    ejes[1].set_ylabel("Cuadros")
    ejes[1].set_title(f"Mediana {tabla['error_area_pct'].median():+.2f} %", fontsize=8)
    for ax in ejes:
        ax.grid(color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_antes_despues(ruta):
    config = json.loads((rutas.CONFIG / "pacientes_desarrollo.json").read_text(encoding="utf-8"))
    configs = ("base", "nlm_clahe", "clahe")
    fig, ejes = plt.subplots(len(config["pacientes"]), 1 + len(configs),
                             figsize=(3 * (1 + len(configs)), 3.1 * len(config["pacientes"])))
    for fila, (q, paciente) in zip(ejes, config["pacientes"].items()):
        imagen, mascara = datos.cargar_cuadro("train", paciente, "4CH", "ED")
        fila[0].imshow(imagen, cmap="gray", vmin=0, vmax=255)
        fila[0].contour(datos.cavidad(mascara), levels=[0.5], colors="#257de0", linewidths=1)
        fila[0].set_title(f"{paciente} 4CH ED ({q})\noriginal {imagen.shape[1]}×{imagen.shape[0]} px", fontsize=8)
        for ax, config_nombre in zip(fila[1:], configs):
            entrada = preproceso.preparar(imagen, mascara, config_nombre)
            t = entrada["transformacion"]
            ax.imshow(entrada["x"], cmap="gray", vmin=0, vmax=1)
            ax.contour(entrada["y"], levels=[0.5], colors="#257de0", linewidths=1)
            a, i = t["relleno_arriba"], t["relleno_izquierda"]
            ax.add_patch(plt.Rectangle((i - 0.5, a - 0.5), t["ancho_redimensionado"], t["alto_redimensionado"],
                                       fill=False, edgecolor="#f47230", linewidth=1, linestyle="--"))
            nota = " (descartada)" if config_nombre not in preproceso.cargar_config()["experimento"] else ""
            ax.set_title(f"entrada {config_nombre}{nota} 256×256\nrelleno izq/der {t['relleno_izquierda']}/"
                         f"{t['relleno_derecha']} px", fontsize=8)
        for ax in fila:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    metadatos = datos.leer_metadatos()
    tabla = ida_y_vuelta(metadatos)
    tabla.to_csv(rutas.resultados(CARPETA, "ida_y_vuelta_por_cuadro.csv"), index=False)

    resumen = tabla.groupby("particion")[["dice", "error_area_pct"]].describe(percentiles=[0.05, 0.5]).round(4)
    resumen.to_csv(rutas.resultados(CARPETA, "ida_y_vuelta_resumen.csv"))
    print(resumen.T.to_string())
    peor = tabla.nsmallest(3, "dice")[["archivo", "particion", "escala", "dice", "error_area_pct"]]
    print("\nPeores casos:\n" + peor.to_string(index=False))

    registro.registrar(
        parte="2", analisis="control ida y vuelta de la mascara", metodo="vecino 256 -> bilineal + umbral",
        parametros={"tamano": 256, "umbral": 0.5}, conjunto="train+validation+test (2000 cuadros)",
        n=len(tabla), estadistico="media",
        metricas={"dice": (float(tabla["dice"].mean()), float(tabla["dice"].std())),
                  "dice_minimo": float(tabla["dice"].min()),
                  "error_area_pct": (float(tabla["error_area_pct"].mean()), float(tabla["error_area_pct"].std()))})

    figura_ida_y_vuelta(tabla, rutas.resultados(CARPETA, "fig_ida_y_vuelta.png"))
    figura_antes_despues(rutas.resultados(CARPETA, "fig_antes_despues.png"))
    print(f"Resultados en {rutas.resultados(CARPETA).relative_to(rutas.RAIZ)}")


if __name__ == "__main__":
    main()
