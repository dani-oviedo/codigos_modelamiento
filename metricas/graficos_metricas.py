# ============================================================
# graficos_metricas_sexo_enfermedad.py
#
# Genera por cada métrica:
# 1. Perfiles individuales y mediana por grupo.
# 2. Puntos individuales por sexo y enfermedad.
#
# Corrección:
# - Elimina filas completamente vacías.
# - Detecta filas incompletas y las guarda para revisión.
#
# Solo guarda imágenes. No muestra ventanas.
# ============================================================

from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

ARCHIVO_DATOS = BASE / ""datos_ratones_id.csv""

SALIDA = BASE / "graficos_metricas_sexo_enfermedad"

COLORES = {
    "Control": "#269C99",
    "Alzheimer": "#B45A9B",
}

ORDEN_GRUPOS = ["Control", "Alzheimer"]
ORDEN_SEXOS = ["Hembra", "Macho"]

NOMBRES_SEXO = {
    "Hembra": "Hembras",
    "Macho": "Machos",
}

CONDICIONES = [2, 4, 6]

ETIQUETAS_CONDICION = {
    2: "02",
    4: "04",
    6: "06",
}

ETIQUETA_X = (
    "Condición experimental — frecuencia creciente →"
)

METRICAS = {
    "C": {
        "columnas": {
            2: "c2",
            4: "c4",
            6: "c6",
        },
        "titulo": (
            "Spearman: distancia–correlación de Pearson"
        ),
        "eje_y": "Spearman ρ: distancia–Pearson",
        "archivo": "spearman_pearson",
    },
    "STTC": {
        "columnas": {
            2: "sttc 2",
            4: "sttc 4",
            6: "sttc 6",
        },
        "titulo": "Spearman: distancia–STTC",
        "eje_y": "Spearman ρ: distancia–STTC",
        "archivo": "spearman_sttc",
    },
    "Moran": {
        "columnas": {
            2: "moran 2",
            4: "moran 4",
            6: "moran 6",
        },
        "titulo": (
            "Autocorrelación espacial de la actividad"
        ),
        "eje_y": "Índice de Moran I",
        "archivo": "moran",
    },
}

DPI = 300
SEMILLA = 2026

MISMA_ESCALA_SPEARMAN = True
MOSTRAR_IDS = False

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 2. FUNCIONES DE LIMPIEZA
# ============================================================

def normalizar_texto(valor):
    texto = str(valor).strip().lower()

    texto = "".join(
        caracter
        for caracter in unicodedata.normalize("NFD", texto)
        if unicodedata.category(caracter) != "Mn"
    )

    return " ".join(texto.split())


def guardar_revision(tabla, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)

    destino = SALIDA / nombre

    revision = tabla.copy()

    revision.insert(
        0,
        "indice_fila",
        revision.index
    )

    revision.to_csv(
        destino,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFilas para revisar:")
    print(revision.to_string(index=False))
    print(f"\nArchivo de revisión: {destino}")

    return destino


# ============================================================
# 3. CARGA Y VALIDACIÓN
# ============================================================

def cargar_datos():
    if not ARCHIVO_DATOS.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo:\n{ARCHIVO_DATOS}"
        )

    tabla = pd.read_csv(
        ARCHIVO_DATOS,
        dtype=str,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
    )

    tabla.columns = (
        tabla.columns
        .str.strip()
        .str.lower()
    )

    if tabla.columns.duplicated().any():
        raise ValueError(
            "Hay nombres de columnas duplicados "
            "después de normalizar los encabezados."
        )

    # Convertir celdas vacías o con espacios a valores ausentes.
    tabla = tabla.replace(
        r"^\s*$",
        np.nan,
        regex=True
    )

    # Eliminar columnas vacías de exportación, por ejemplo:
    # Unnamed: 12, Unnamed: 13...
    columnas_extra_vacias = [
        columna
        for columna in tabla.columns
        if columna.startswith("unnamed:")
        and tabla[columna].isna().all()
    ]

    tabla = tabla.drop(
        columns=columnas_extra_vacias
    )

    columnas_metricas = [
        columna
        for especificacion in METRICAS.values()
        for columna in especificacion["columnas"].values()
    ]

    requeridas = {
        "id",
        "tipo",
        "sexo",
        *columnas_metricas,
    }

    faltantes = requeridas - set(tabla.columns)

    if faltantes:
        raise ValueError(
            f"Faltan columnas: {sorted(faltantes)}\n"
            f"Columnas encontradas: {list(tabla.columns)}"
        )

    # --------------------------------------------------------
    # CORRECCIÓN: FILAS VACÍAS E INCOMPLETAS
    # --------------------------------------------------------

    n_antes = len(tabla)

    tabla = tabla.dropna(how="all").copy()

    print(
        "\nFilas completamente vacías eliminadas:",
        n_antes - len(tabla)
    )

    if tabla.empty:
        raise ValueError(
            "El archivo no contiene filas con datos."
        )

    campos_obligatorios = ["id", "tipo", "sexo"]

    filas_incompletas = (
        tabla[campos_obligatorios]
        .isna()
        .any(axis=1)
    )

    if filas_incompletas.any():
        destino = guardar_revision(
            tabla.loc[filas_incompletas],
            "filas_incompletas_revisar.csv"
        )

        raise ValueError(
            "Hay filas con datos a las que les falta "
            "ID, tipo o sexo. "
            f"Corrige el CSV original revisando:\n{destino}"
        )

    # --------------------------------------------------------
    # VALIDAR IDENTIFICADORES
    # --------------------------------------------------------

    tabla["id"] = tabla["id"].str.strip()

    duplicadas = tabla["id"].duplicated(keep=False)

    if duplicadas.any():
        destino = guardar_revision(
            tabla.loc[duplicadas],
            "ids_duplicados_revisar.csv"
        )

        raise ValueError(
            "Hay IDs duplicados. Cada perfil debe tener "
            "un identificador único. "
            f"Revisa:\n{destino}"
        )

    # --------------------------------------------------------
    # NORMALIZAR ENFERMEDAD Y SEXO
    # --------------------------------------------------------

    mapa_grupos = {
        "control": "Control",
        "alzheimer": "Alzheimer",
        "alzaheimer": "Alzheimer",
        "alzheimer's": "Alzheimer",
    }

    mapa_sexos = {
        "hembra": "Hembra",
        "hembras": "Hembra",
        "macho": "Macho",
        "machos": "Macho",
    }

    tabla["grupo"] = (
        tabla["tipo"]
        .map(normalizar_texto)
        .map(mapa_grupos)
    )

    tabla["sexo_grafico"] = (
        tabla["sexo"]
        .map(normalizar_texto)
        .map(mapa_sexos)
    )

    grupos_invalidos = tabla["grupo"].isna()

    if grupos_invalidos.any():
        destino = guardar_revision(
            tabla.loc[grupos_invalidos],
            "grupos_no_reconocidos.csv"
        )

        raise ValueError(
            "Hay etiquetas de enfermedad no reconocidas. "
            f"Revisa:\n{destino}"
        )

    sexos_invalidos = tabla["sexo_grafico"].isna()

    if sexos_invalidos.any():
        destino = guardar_revision(
            tabla.loc[sexos_invalidos],
            "sexos_no_reconocidos.csv"
        )

        raise ValueError(
            "Hay etiquetas de sexo no reconocidas. "
            f"Revisa:\n{destino}"
        )

    # --------------------------------------------------------
    # CONVERTIR MÉTRICAS A NÚMEROS
    # --------------------------------------------------------

    for columna in columnas_metricas:
        original = tabla[columna].str.strip()

        valores = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalidos = (
            original.notna()
            & valores.isna()
        )

        if invalidos.any():
            destino = guardar_revision(
                tabla.loc[invalidos],
                "valores_no_numericos_revisar.csv"
            )

            raise ValueError(
                f"Hay valores no numéricos en '{columna}'. "
                f"Revisa:\n{destino}"
            )

        if np.isinf(
            valores.to_numpy(dtype=float)
        ).any():
            raise ValueError(
                f"Hay valores infinitos en '{columna}'."
            )

        tabla[columna] = valores

    n_ausentes = int(
        tabla[columnas_metricas].isna().sum().sum()
    )

    if n_ausentes:
        print(
            f"Aviso: hay {n_ausentes} valores de métricas "
            "ausentes. Se omitirán esos puntos, "
            "sin reemplazarlos por cero."
        )

    # --------------------------------------------------------
    # CONVERTIR A FORMATO LARGO
    # --------------------------------------------------------

    partes = []

    for metrica, especificacion in METRICAS.items():
        for condicion, columna in (
            especificacion["columnas"].items()
        ):
            parte = tabla[
                [
                    "id",
                    "grupo",
                    "sexo_grafico",
                    columna,
                ]
            ].copy()

            parte = parte.rename(columns={
                "sexo_grafico": "sexo",
                columna: "valor",
            })

            parte["metrica"] = metrica
            parte["condicion"] = condicion

            partes.append(parte)

    datos = pd.concat(
        partes,
        ignore_index=True
    )

    return tabla, datos


# ============================================================
# 4. FUNCIONES GRÁFICAS COMUNES
# ============================================================

def limites_verticales(valores):
    valores = np.asarray(
        valores,
        dtype=float
    )

    valores = valores[np.isfinite(valores)]

    if len(valores) == 0:
        return -0.1, 0.1

    minimo = min(float(valores.min()), 0.0)
    maximo = max(float(valores.max()), 0.0)

    amplitud = maximo - minimo
    margen = max(amplitud * 0.12, 0.015)

    return minimo - margen, maximo + margen


def preparar_eje(ax, limites):
    ax.set_ylim(*limites)
    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        alpha=0.22
    )

    ax.axhline(
        0,
        color="#666666",
        linestyle="--",
        linewidth=0.8,
        alpha=0.65,
        zorder=0,
    )


def guardar(fig, nombre):
    destino = SALIDA / nombre

    fig.savefig(
        destino,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Guardado: {destino}")


# ============================================================
# 5. GRÁFICO 1: PERFILES INDIVIDUALES
# ============================================================

def graficar_perfiles(
    datos,
    metrica,
    especificacion,
    limites
):
    seleccion = datos[
        datos["metrica"] == metrica
    ]

    fig, ejes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        sharey=True,
    )

    posiciones = np.arange(
        len(CONDICIONES)
    )

    for ax, sexo in zip(ejes, ORDEN_SEXOS):
        datos_sexo = seleccion[
            seleccion["sexo"] == sexo
        ]

        for grupo in ORDEN_GRUPOS:
            datos_grupo = datos_sexo[
                datos_sexo["grupo"] == grupo
            ]

            for identificador, datos_id in (
                datos_grupo.groupby(
                    "id",
                    sort=True
                )
            ):
                serie = (
                    datos_id
                    .set_index("condicion")["valor"]
                    .reindex(CONDICIONES)
                )

                valores = serie.to_numpy(
                    dtype=float
                )

                ax.plot(
                    posiciones,
                    valores,
                    color=COLORES[grupo],
                    linewidth=1.1,
                    alpha=0.40,
                    marker="o",
                    markersize=4,
                    zorder=2,
                )

                if MOSTRAR_IDS:
                    validos = np.flatnonzero(
                        np.isfinite(valores)
                    )

                    if len(validos):
                        ultimo = validos[-1]

                        ax.annotate(
                            identificador,
                            (
                                posiciones[ultimo],
                                valores[ultimo],
                            ),
                            xytext=(5, 0),
                            textcoords="offset points",
                            fontsize=7,
                            color=COLORES[grupo],
                        )

            medianas = (
                datos_grupo
                .groupby("condicion")["valor"]
                .median()
                .reindex(CONDICIONES)
            )

            n_ids = datos_grupo.loc[
                datos_grupo["valor"].notna(),
                "id"
            ].nunique()

            if n_ids:
                ax.plot(
                    posiciones,
                    medianas.to_numpy(dtype=float),
                    color=COLORES[grupo],
                    linewidth=3,
                    marker="o",
                    markersize=7,
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    label=(
                        f"{grupo} — "
                        f"n = {n_ids} IDs con datos"
                    ),
                    zorder=5,
                )

        ax.set_title(
            NOMBRES_SEXO[sexo]
        )

        ax.set_xticks(
            posiciones,
            [
                ETIQUETAS_CONDICION[c]
                for c in CONDICIONES
            ],
        )

        ax.set_xlim(
            -0.18,
            2.35 if MOSTRAR_IDS else 2.18
        )

        ax.set_xlabel(ETIQUETA_X)

        preparar_eje(ax, limites)

        handles, labels = (
            ax.get_legend_handles_labels()
        )

        if handles:
            ax.legend(
                frameon=False,
                fontsize=9,
                loc="best",
            )

    ejes[0].set_ylabel(
        especificacion["eje_y"]
    )

    fig.suptitle(
        especificacion["titulo"],
        y=0.98
    )

    fig.text(
        0.5,
        0.025,
        "Líneas finas: cada ID · "
        "Línea gruesa: mediana del grupo",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 0.92]
    )

    guardar(
        fig,
        "grafico_1_perfiles_"
        f"{especificacion['archivo']}.png",
    )


# ============================================================
# 6. GRÁFICO 2: PUNTOS POR SEXO Y ENFERMEDAD
# ============================================================

def graficar_puntos(
    datos,
    metrica,
    especificacion,
    limites
):
    seleccion = datos[
        datos["metrica"] == metrica
    ]

    fig, ejes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
        sharey=True,
    )

    rng = np.random.default_rng(
        SEMILLA
    )

    ids = sorted(
        seleccion["id"].unique()
    )

    desplazamiento_id = {
        identificador: rng.uniform(-0.055, 0.055)
        for identificador in ids
    }

    desplazamiento_grupo = {
        "Control": -0.16,
        "Alzheimer": 0.16,
    }

    for ax, condicion in zip(
        ejes,
        CONDICIONES
    ):
        datos_condicion = seleccion[
            seleccion["condicion"] == condicion
        ]

        for posicion_sexo, sexo in enumerate(
            ORDEN_SEXOS
        ):
            for grupo in ORDEN_GRUPOS:
                subgrupo = datos_condicion[
                    (datos_condicion["sexo"] == sexo)
                    & (
                        datos_condicion["grupo"]
                        == grupo
                    )
                ].dropna(
                    subset=["valor"]
                )

                centro = (
                    posicion_sexo
                    + desplazamiento_grupo[grupo]
                )

                posiciones_x = [
                    centro
                    + desplazamiento_id[identificador]
                    for identificador in subgrupo["id"]
                ]

                ax.scatter(
                    posiciones_x,
                    subgrupo["valor"],
                    s=60,
                    color=COLORES[grupo],
                    edgecolors="white",
                    linewidths=0.7,
                    alpha=0.9,
                    zorder=3,
                )

                if not subgrupo.empty:
                    mediana = (
                        subgrupo["valor"].median()
                    )

                    ax.hlines(
                        mediana,
                        centro - 0.085,
                        centro + 0.085,
                        color=COLORES[grupo],
                        linewidth=3,
                        zorder=5,
                    )

                ax.text(
                    centro,
                    0.025,
                    f"n={len(subgrupo)}",
                    transform=(
                        ax.get_xaxis_transform()
                    ),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=COLORES[grupo],
                )

        ax.set_title(
            "Condición "
            f"{ETIQUETAS_CONDICION[condicion]}"
        )

        ax.set_xticks(
            [0, 1],
            ["Hembras", "Machos"],
        )

        ax.set_xlim(
            -0.45,
            1.45
        )

        preparar_eje(ax, limites)

    ejes[0].set_ylabel(
        especificacion["eje_y"]
    )

    leyenda = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=COLORES[grupo],
            markersize=8,
            label=grupo,
        )
        for grupo in ORDEN_GRUPOS
    ]

    fig.suptitle(
        especificacion["titulo"],
        y=0.99
    )

    fig.legend(
        handles=leyenda,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )

    fig.text(
        0.5,
        0.025,
        "Cada punto: un ID · "
        "Segmento horizontal: mediana · "
        "02 → 04 → 06: frecuencia creciente",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 0.84]
    )

    guardar(
        fig,
        "grafico_2_puntos_"
        f"{especificacion['archivo']}.png",
    )


# ============================================================
# 7. EJECUCIÓN
# ============================================================

def main():
    SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    tabla_original, datos = cargar_datos()

    if datos["valor"].notna().sum() == 0:
        raise ValueError(
            "No hay valores numéricos disponibles "
            "para generar gráficos."
        )

    print("\nIDs por sexo y enfermedad:")

    print(
        tabla_original
        .groupby(
            ["sexo_grafico", "grupo"]
        )["id"]
        .nunique()
        .to_string()
    )

    limites_por_metrica = {
        metrica: limites_verticales(
            datos.loc[
                datos["metrica"] == metrica,
                "valor",
            ]
        )
        for metrica in METRICAS
    }

    if MISMA_ESCALA_SPEARMAN:
        limites_comunes = limites_verticales(
            datos.loc[
                datos["metrica"].isin(
                    ["C", "STTC"]
                ),
                "valor",
            ]
        )

        limites_por_metrica["C"] = (
            limites_comunes
        )

        limites_por_metrica["STTC"] = (
            limites_comunes
        )

    for metrica, especificacion in METRICAS.items():
        seleccion = datos[
            datos["metrica"] == metrica
        ]

        if seleccion["valor"].notna().sum() == 0:
            print(
                f"Sin valores para {metrica}; "
                "se omite."
            )
            continue

        graficar_perfiles(
            datos,
            metrica,
            especificacion,
            limites_por_metrica[metrica],
        )

        graficar_puntos(
            datos,
            metrica,
            especificacion,
            limites_por_metrica[metrica],
        )

    print(
        "\nImágenes guardadas en:\n"
        f"{SALIDA}"
    )

    print(
        "\nn corresponde al número de IDs "
        "con datos disponibles; no se asume "
        "automáticamente que cada ID sea "
        "un animal independiente."
    )


if __name__ == "__main__":
    main()