"""Parte 1 · Descripción del dataset y elección de pacientes de desarrollo.

Lee resultados/parte1/cuadros.csv (de `pixi run verificar`) y genera en resultados/parte1/:
  resumen_particiones.csv   pacientes, cuadros, calidad, sexo, edad, FE, tamaños y áreas por partición
  fig_fe_particiones.png    distribución de la FE publicada por partición
  fig_tamanos.png           tamaño de los cuadros (alto x ancho) por partición
  pacientes_desarrollo.png  los 4 cuadros de los pacientes de desarrollo con contornos expertos

y config/pacientes_desarrollo.json: un paciente de train por nivel de calidad (Good, Medium,
Poor), elegidos con semilla fija. Son los pacientes que usamos todos para inspeccionar el
preprocesamiento, la geometría de Simpson y el widget. Nunca se usan pacientes de test.

Uso:  pixi run describir
"""

import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import measure

from camus import datos, rutas

SEMILLA = 42
COLORES_PARTICION = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
COLORES_ETIQUETA = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
ORDEN_CALIDAD = ("Good", "Medium", "Poor")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def calidad_paciente(cuadros):
    """Calidad del paciente = la peor de sus dos vistas (la etiqueta del dataset es por vista)."""
    rango = {c: i for i, c in enumerate(ORDEN_CALIDAD)}
    peor = cuadros.groupby(["particion", "patient_id"])["image_quality"].agg(
        lambda s: max(s, key=rango.get))
    return peor.rename("calidad_paciente")


def resumen(cuadros):
    pacientes = cuadros.drop_duplicates(["particion", "patient_id"]).set_index(
        ["particion", "patient_id"]).join(calidad_paciente(cuadros))
    areas = cuadros.groupby(["particion", "phase"])["area_cavidad_mm2"].mean().unstack() / 100
    filas = []
    for particion in rutas.PARTICIONES:
        c = cuadros[cuadros["particion"] == particion]
        p = pacientes.loc[particion]
        vistas = c.drop_duplicates(["patient_id", "view"])["image_quality"].value_counts()
        filas.append({
            "particion": particion,
            "pacientes": len(p),
            "cuadros": len(c),
            **{f"vistas_{q}": int(vistas.get(q, 0)) for q in ORDEN_CALIDAD},
            **{f"pacientes_peor_vista_{q}": int((p["calidad_paciente"] == q).sum())
               for q in ORDEN_CALIDAD},
            "mujeres": int((p["sex"] == "F").sum()),
            "edad_media": round(p["age"].mean(), 1),
            "edad_desvio": round(p["age"].std(), 1),
            "fe_media": round(p["ef"].mean(), 1),
            "fe_desvio": round(p["ef"].std(), 1),
            "fe_min": p["ef"].min(),
            "fe_max": p["ef"].max(),
            "fe_menor_45": int((p["ef"] < 45).sum()),
            "alto_min": c["alto_img"].min(), "alto_max": c["alto_img"].max(),
            "ancho_min": c["ancho_img"].min(), "ancho_max": c["ancho_img"].max(),
            "area_cavidad_ED_cm2": round(areas.loc[particion, "ED"], 1),
            "area_cavidad_ES_cm2": round(areas.loc[particion, "ES"], 1),
            "fraccion_fuera_del_sector": round(c["fraccion_ceros"].mean(), 3),
        })
    return pd.DataFrame(filas)


def figura_fe(cuadros, ruta):
    pacientes = cuadros.drop_duplicates(["particion", "patient_id"])
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bordes = np.arange(0, 90, 5)
    for particion in rutas.PARTICIONES:
        fe = pacientes.loc[pacientes["particion"] == particion, "ef"]
        pesos = np.full(len(fe), 100 / len(fe))
        ax.hist(fe, bins=bordes, weights=pesos, histtype="step", linewidth=2,
                color=COLORES_PARTICION[particion],
                label=f"{particion} (n = {len(fe)}, media {fe.mean():.1f} %)")
    ax.set_xlabel("FE publicada (%)")
    ax.set_ylabel("Pacientes de la partición (%)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_tamanos(cuadros, ruta):
    # Un panel por partición: los tamaños son discretos y se superponen mucho.
    fig, ejes = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, sharey=True)
    for ax, particion in zip(ejes, rutas.PARTICIONES):
        c = cuadros[cuadros["particion"] == particion].drop_duplicates(["patient_id", "view"])
        conteo = c.groupby(["ancho_img", "alto_img"]).size().reset_index(name="n")
        ax.scatter(conteo["ancho_img"], conteo["alto_img"], s=12 * conteo["n"] / conteo["n"].max() * 10 + 4,
                   edgecolors="white", linewidths=0.6,
                   color=COLORES_PARTICION[particion])
        ax.set_title(f"{particion} ({len(c)} vistas, máx. {conteo['n'].max()} por tamaño)", fontsize=9)
        ax.set_xlabel("Ancho (px)")
    ejes[0].set_ylabel("Alto (px)")
    fig.suptitle("Tamaño de los cuadros (área del punto ∝ vistas con ese tamaño, relativa a cada panel)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def elegir_pacientes(cuadros):
    calidad = calidad_paciente(cuadros).loc["train"]
    unica = cuadros[cuadros["particion"] == "train"].groupby("patient_id")["image_quality"].nunique()
    rng = np.random.default_rng(SEMILLA)
    elegidos = {}
    for q in ORDEN_CALIDAD:
        # Preferimos pacientes con la misma calidad en ambas vistas, para que el nivel sea claro.
        candidatos = sorted(calidad[(calidad == q) & (unica == 1)].index)
        elegidos[q] = str(rng.choice(candidatos))
    return elegidos


def figura_pacientes(elegidos, ruta):
    combinaciones = [(v, f) for v in datos.VISTAS for f in datos.FASES]
    fig, ejes = plt.subplots(len(elegidos), 4, figsize=(11, 3.3 * len(elegidos)))
    for i, (calidad, paciente) in enumerate(elegidos.items()):
        cuadros = datos.cargar_paciente("train", paciente)
        for j, (vista, fase) in enumerate(combinaciones):
            ax = ejes[i, j]
            imagen, mascara = cuadros[(vista, fase)]["imagen"], cuadros[(vista, fase)]["mascara"]
            ax.imshow(imagen, cmap="gray", vmin=0, vmax=255)
            relleno = np.ma.masked_where(mascara != datos.CAVIDAD, mascara)
            ax.imshow(relleno, cmap=matplotlib.colors.ListedColormap([COLORES_ETIQUETA[1]]), alpha=0.25)
            # La cavidad se dibuja última: su borde coincide con el borde interno del miocardio.
            for etiqueta, color in sorted(COLORES_ETIQUETA.items(), reverse=True):
                for contorno in measure.find_contours((mascara == etiqueta).astype(float), 0.5):
                    ax.plot(contorno[:, 1], contorno[:, 0], color=color, linewidth=1.2)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            ef = cuadros[(vista, fase)]["fila"]["ef"]
            ax.set_title(f"{paciente} · {vista} {fase}" + (f"\ncalidad {calidad} · FE {ef:.0f} %"
                                                            if j == 0 else "\n"), fontsize=9)
    manijas = [plt.Line2D([], [], color=c, linewidth=2) for c in COLORES_ETIQUETA.values()]
    fig.legend(manijas, ["1 cavidad VI", "2 miocardio VI", "3 aurícula izquierda"],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    cuadros = pd.read_csv(rutas.resultados("parte1", "cuadros.csv"))

    tabla = resumen(cuadros)
    tabla.to_csv(rutas.resultados("parte1", "resumen_particiones.csv"), index=False)
    print(tabla.T.to_string(header=False))

    figura_fe(cuadros, rutas.resultados("parte1", "fig_fe_particiones.png"))
    figura_tamanos(cuadros, rutas.resultados("parte1", "fig_tamanos.png"))

    elegidos = elegir_pacientes(cuadros)
    ruta_config = rutas.CONFIG / "pacientes_desarrollo.json"
    ruta_config.write_text(json.dumps({
        "descripcion": "Pacientes de train para inspección visual (uno por calidad, misma calidad en "
                       f"ambas vistas, semilla {SEMILLA}). Nunca usar pacientes de test.",
        "particion": "train",
        "pacientes": elegidos,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPacientes de desarrollo: {elegidos}")

    figura_pacientes(elegidos, rutas.resultados("parte1", "pacientes_desarrollo.png"))
    print(f"Figuras y tablas en {rutas.resultados('parte1').relative_to(rutas.RAIZ)}")


if __name__ == "__main__":
    main()
