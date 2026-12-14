# ======================================================================
# mapas_tipo_funcional.py
#
# Clasificación preliminar por PI y mapas espaciales.
# Procesa registros 02, 04 y 06 con coordenadas compartidas.
#
# NO calcula STTC, correlaciones, distancias ni Moran.
#
# Genera por registro:
# - CSV de clasificación y coordenadas por unidad.
# - CSV de conteos por ubicación y categoría.
# - Mapa conjunto con sectores por categoría.
# - Mapas separados ON, OFF y candidata ON-OFF.
# - Mapa de unidades sin clasificación, si existen.
# ======================================================================

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch


# ======================================================================
# 1. CONFIGURACIÓN
# ======================================================================

BASE = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)


REGISTROS = {
    "02": {
        "hdf5": BASE / "MR-0692-t2" /"sorting"/ "MR-0692-t2_datos0002.result.curated.hdf5",
        "eventos": BASE / "MR-0692-t2" /"sync" / "datos0002" / "event_list_MR-0692-t2_datos0002_chirp.csv",
    },
    "04": {
        "hdf5": BASE / "MR-0692-t2" /"sorting"/ "MR-0692-t2_datos0004.result.curated.hdf5",
        "eventos": BASE / "MR-0692-t2" /"sync" / "datos0004" / "event_list_MR-0692-t2_datos0004_chirp.csv",
    },
    "06": {
        "hdf5": BASE / "MR-0692-t2" /"sorting"/ "MR-0692-t2_datos0006.result.curated.hdf5",
        "eventos": BASE / "MR-0692-t2" /"sync" / "datos0006" /"event_list_MR-0692-t2_datos0006_chirp.csv",
    },
}

ARCHIVO_COORDENADAS = BASE / "MR-0692-t2" / "datos0013_unit_coordinates.csv"



# Para analizar solo uno, usa por ejemplo: ["02"].
REGISTROS_A_ANALIZAR = ["02", "04", "06"]

CARPETA_SALIDA = (
    BASE
    / "MR-0692-t2"
    / "resultados_tipo_funcional"
)

SAMPLING_RATE = 20000
MIN_SPIKES_TOTAL = 20
UMBRAL_PI = 0.33

MOSTRAR_FIGURAS = False
MOSTRAR_IDS = False

COLORES = {
    "ON": "#E64B8A",
    "OFF": "#5863C4",
    "ON-OFF": "#E9A23B",
    "NO_CLASIFICADA": "#A0A0A0",
}

ETIQUETAS = {
    "ON": "ON por PI",
    "OFF": "OFF por PI",
    "ON-OFF": "Candidata ON-OFF por PI",
    "NO_CLASIFICADA": "Sin clasificación",
}

ORDEN_TIPOS = [
    "ON",
    "OFF",
    "ON-OFF",
    "NO_CLASIFICADA",
]


# ======================================================================
# 2. FUNCIONES AUXILIARES
# ======================================================================

def validar_archivos(archivos):
    faltantes = [
        str(archivo)
        for archivo in archivos
        if not Path(archivo).is_file()
    ]

    if faltantes:
        raise FileNotFoundError(
            "No se encontraron estos archivos:\n"
            + "\n".join(faltantes)
        )


def obtener_numero_unidad(nombre):
    coincidencia = re.search(r"(\d+)$", str(nombre).strip())

    if coincidencia is None:
        raise ValueError(
            f"No se pudo extraer el número de unidad desde: {nombre}"
        )

    return int(coincidencia.group(1))


def clasificar_pi(pi):
    if not np.isfinite(pi):
        return "NO_CLASIFICADA"

    if pi >= UMBRAL_PI:
        return "ON"

    if pi <= -UMBRAL_PI:
        return "OFF"

    return "ON-OFF"


def contar_spikes_en_eventos(spikes, eventos):
    total = 0

    for evento in eventos.itertuples(index=False):
        inicio = int(evento.start_event)
        fin = int(evento.end_event)

        izquierda = np.searchsorted(
            spikes, inicio, side="left"
        )
        derecha = np.searchsorted(
            spikes, fin, side="left"
        )

        total += derecha - izquierda

    return int(total)


def duracion_total_segundos(eventos):
    duraciones = (
        eventos["end_event"] - eventos["start_event"]
    )

    return float(duraciones.sum() / SAMPLING_RATE)


def formato_mapa(ax, limites):
    xmin, xmax, ymin, ymax = limites

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("x (unidades del CSV)")
    ax.set_ylabel("y (unidades del CSV)")

    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)


def guardar_figura(fig, destino):
    fig.savefig(
        destino,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Figura guardada: {destino}")

    if MOSTRAR_FIGURAS:
        plt.show()

    plt.close(fig)


# ======================================================================
# 3. CARGAR COORDENADAS COMPARTIDAS
# ======================================================================

def cargar_coordenadas():
    coordenadas = pd.read_csv(ARCHIVO_COORDENADAS)
    coordenadas.columns = coordenadas.columns.str.strip()

    requeridas = {"Unit", "electrode", "x", "y"}
    faltantes = requeridas - set(coordenadas.columns)

    if faltantes:
        raise ValueError(
            "Faltan columnas en el archivo de coordenadas: "
            f"{sorted(faltantes)}.\n"
            f"Columnas encontradas: {list(coordenadas.columns)}"
        )

    if coordenadas["Unit"].isna().any():
        raise ValueError(
            "Hay filas sin identificador en la columna Unit."
        )

    coordenadas["unit_number"] = (
        coordenadas["Unit"]
        .astype(str)
        .map(obtener_numero_unidad)
    )

    # Permitir únicamente filas duplicadas idénticas.
    coordenadas = coordenadas.drop_duplicates(
        subset=["unit_number", "electrode", "x", "y"]
    ).copy()

    duplicadas = coordenadas[
        coordenadas["unit_number"].duplicated(keep=False)
    ]

    if not duplicadas.empty:
        duplicadas.to_csv(
            CARPETA_SALIDA / "error_coordenadas_duplicadas.csv",
            index=False
        )

        raise ValueError(
            "Hay unidades con más de una asignación de coordenadas. "
            "Revisa error_coordenadas_duplicadas.csv."
        )

    for columna in ["x", "y"]:
        coordenadas[columna] = pd.to_numeric(
            coordenadas[columna],
            errors="coerce"
        )

    posicion_valida = np.isfinite(
        coordenadas[["x", "y"]].to_numpy(dtype=float)
    ).all(axis=1)

    if not posicion_valida.all():
        coordenadas.loc[~posicion_valida].to_csv(
            CARPETA_SALIDA / "coordenadas_invalidas.csv",
            index=False
        )

        print(
            "Filas excluidas por coordenadas inválidas:",
            int((~posicion_valida).sum())
        )

    coordenadas = coordenadas.loc[posicion_valida].copy()

    if coordenadas.empty:
        raise ValueError("No hay coordenadas válidas.")

    return coordenadas.set_index("unit_number")


# ======================================================================
# 4. CARGAR EVENTOS ON Y OFF
# ======================================================================

def cargar_eventos(archivo_eventos):
    eventos = pd.read_csv(archivo_eventos)
    eventos.columns = eventos.columns.str.strip()

    requeridas = {
        "start_event",
        "end_event",
        "subevent_name",
        "repetition_name",
    }

    faltantes = requeridas - set(eventos.columns)

    if faltantes:
        raise ValueError(
            f"Faltan columnas en eventos: {sorted(faltantes)}"
        )

    eventos = eventos.dropna(
        subset=list(requeridas)
    ).copy()

    eventos["subevent_name"] = (
        eventos["subevent_name"]
        .astype(str)
        .str.strip()
    )

    eventos = eventos[
        eventos["subevent_name"].isin(["ON", "OFF"])
    ].copy()

    if eventos.empty:
        raise ValueError("No se encontraron eventos ON ni OFF.")

    for columna in ["start_event", "end_event"]:
        valores = pd.to_numeric(
            eventos[columna],
            errors="coerce"
        )

        if (
            valores.isna().any()
            or not np.isfinite(valores.to_numpy()).all()
        ):
            raise ValueError(
                f"La columna {columna} contiene tiempos inválidos."
            )

        if not np.equal(valores, np.floor(valores)).all():
            raise ValueError(
                f"{columna} contiene tiempos no enteros. "
                "Este script espera tiempos en muestras."
            )

        eventos[columna] = valores.astype(np.int64)

    if (eventos["start_event"] < 0).any():
        raise ValueError("Hay eventos con inicio negativo.")

    if (
        eventos["end_event"] <= eventos["start_event"]
    ).any():
        raise ValueError(
            "Hay eventos con duración nula o negativa."
        )

    eventos = eventos.sort_values(
        "start_event"
    ).reset_index(drop=True)

    inicios = eventos["start_event"].to_numpy()
    finales = eventos["end_event"].to_numpy()

    if np.any(
        inicios[1:] < np.maximum.accumulate(finales)[:-1]
    ):
        raise ValueError(
            "Hay intervalos ON/OFF superpuestos."
        )

    eventos_on = eventos[
        eventos["subevent_name"] == "ON"
    ].copy()

    eventos_off = eventos[
        eventos["subevent_name"] == "OFF"
    ].copy()

    if eventos_on.empty or eventos_off.empty:
        raise ValueError(
            "Se necesitan eventos ON y OFF para calcular PI."
        )

    duracion_on = duracion_total_segundos(eventos_on)
    duracion_off = duracion_total_segundos(eventos_off)

    print(f"Intervalos ON: {len(eventos_on)}")
    print(f"Intervalos OFF: {len(eventos_off)}")
    print(f"Duración acumulada ON: {duracion_on:.4f} s")
    print(f"Duración acumulada OFF: {duracion_off:.4f} s")

    # Conserva el PI de conteos del código original.
    if not np.isclose(
        duracion_on,
        duracion_off,
        rtol=0.001,
        atol=1 / SAMPLING_RATE
    ):
        raise ValueError(
            "Las duraciones acumuladas ON y OFF son distintas. "
            "El PI de conteos requiere exposiciones equivalentes."
        )

    return eventos_on, eventos_off


# ======================================================================
# 5. CARGAR SPIKES
# ======================================================================

def cargar_spikes(archivo_hdf5, carpeta_registro):
    spikes_dict = {}
    unidades_hdf5 = set()
    resumen_carga = []

    with h5py.File(archivo_hdf5, "r") as archivo:
        if "spiketimes" not in archivo:
            raise KeyError(
                "No existe el grupo 'spiketimes' en el HDF5."
            )

        grupo = archivo["spiketimes"]

        if not isinstance(grupo, h5py.Group):
            raise TypeError(
                "'spiketimes' debe ser un grupo de datasets."
            )

        for nombre, dataset in grupo.items():
            if not isinstance(dataset, h5py.Dataset):
                continue

            unidad = obtener_numero_unidad(nombre)

            if unidad in unidades_hdf5:
                raise ValueError(
                    f"Más de un dataset corresponde a la unidad "
                    f"{unidad}."
                )

            unidades_hdf5.add(unidad)

            valores = np.asarray(
                dataset[()]
            ).reshape(-1)

            if (
                not np.issubdtype(valores.dtype, np.number)
                or np.iscomplexobj(valores)
            ):
                raise ValueError(
                    f"{nombre} no contiene tiempos numéricos reales."
                )

            if not np.isfinite(valores).all():
                raise ValueError(
                    f"{nombre} contiene tiempos no finitos."
                )

            if not np.equal(
                valores, np.floor(valores)
            ).all():
                raise ValueError(
                    f"{nombre} contiene tiempos no enteros. "
                    "Comprueba si están en segundos en lugar "
                    "de muestras."
                )

            spikes = valores.astype(np.int64)
            spikes = np.unique(spikes[spikes >= 0])

            incluida = len(spikes) >= MIN_SPIKES_TOTAL

            resumen_carga.append({
                "unit_number": unidad,
                "n_spikes_total": len(spikes),
                "supera_filtro_spikes": incluida,
            })

            if incluida:
                spikes_dict[unidad] = spikes

    pd.DataFrame(
        resumen_carga,
        columns=[
            "unit_number",
            "n_spikes_total",
            "supera_filtro_spikes",
        ]
    ).to_csv(
        carpeta_registro / "resumen_carga_unidades.csv",
        index=False
    )

    print(f"Unidades encontradas en HDF5: {len(unidades_hdf5)}")
    print(
        f"Unidades con al menos {MIN_SPIKES_TOTAL} spikes: "
        f"{len(spikes_dict)}"
    )

    if not spikes_dict:
        raise ValueError(
            "Ninguna unidad supera el filtro de spikes."
        )

    return spikes_dict, unidades_hdf5


# ======================================================================
# 6. GENERAR MAPAS
# ======================================================================

def generar_mapas(
    tabla_mapa,
    coordenadas,
    carpeta_registro,
    registro
):
    conteos = (
        tabla_mapa
        .groupby(["x", "y", "tipo_funcional"])
        .size()
        .unstack("tipo_funcional", fill_value=0)
        .reindex(columns=ORDEN_TIPOS, fill_value=0)
        .reset_index()
    )

    conteos["n_unidades"] = (
        conteos[ORDEN_TIPOS].sum(axis=1)
    )

    conteos.to_csv(
        carpeta_registro / "conteos_por_ubicacion_y_tipo.csv",
        index=False
    )

    posiciones_csv = (
        coordenadas[["x", "y"]]
        .drop_duplicates()
    )

    separaciones = []

    for eje in ["x", "y"]:
        valores = np.sort(coordenadas[eje].unique())
        diferencias = np.diff(valores)

        separaciones.extend(
            diferencias[diferencias > 0]
        )

    paso = (
        float(np.min(separaciones))
        if separaciones
        else 100.0
    )

    radio = 0.23 * paso
    margen = 0.7 * paso

    limites = (
        coordenadas["x"].min() - margen,
        coordenadas["x"].max() + margen,
        coordenadas["y"].min() - margen,
        coordenadas["y"].max() + margen,
    )

    nombre_registro = f"MR-0691 — Registro {registro}"

    # ------------------------------------------------------------------
    # Mapa conjunto: sectores por categoría en cada ubicación.
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 9))

    ax.scatter(
        posiciones_csv["x"],
        posiciones_csv["y"],
        marker="s",
        s=50,
        facecolors="none",
        edgecolors="#D5D5D5",
        linewidths=0.7
    )

    for _, fila in conteos.iterrows():
        total = int(fila["n_unidades"])
        angulo = 90.0

        for tipo in ORDEN_TIPOS:
            cantidad = int(fila[tipo])

            if cantidad == 0:
                continue

            amplitud = 360.0 * cantidad / total

            ax.add_patch(
                Wedge(
                    center=(fila["x"], fila["y"]),
                    r=radio,
                    theta1=angulo,
                    theta2=angulo + amplitud,
                    facecolor=COLORES[tipo],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3
                )
            )

            angulo += amplitud

    formato_mapa(ax, limites)

    ax.set_title(
        f"{nombre_registro}\n"
        "Clasificación preliminar por PI",
        pad=15
    )

    leyenda = []

    for tipo in ORDEN_TIPOS:
        cantidad = int(
            (tabla_mapa["tipo_funcional"] == tipo).sum()
        )

        leyenda.append(
            Patch(
                facecolor=COLORES[tipo],
                label=(
                    f"{ETIQUETAS[tipo]}: "
                    f"{cantidad} unidades"
                )
            )
        )

    leyenda.append(
        Patch(
            facecolor="none",
            edgecolor="#D5D5D5",
            label="Posición disponible en CSV"
        )
    )

    ax.legend(
        handles=leyenda,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        title="Sectores = proporción de unidades"
    )

    fig.tight_layout()

    guardar_figura(
        fig,
        carpeta_registro / "mapa_conjunto_tipos_PI.png"
    )

    # ------------------------------------------------------------------
    # Mapas separados: cuadrados por ubicación.
    # ------------------------------------------------------------------

    for tipo in ORDEN_TIPOS:
        seleccion = conteos[
            conteos[tipo] > 0
        ].copy()

        if seleccion.empty:
            print(
                "Sin unidades en categoría:",
                ETIQUETAS[tipo]
            )
            continue

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.scatter(
            posiciones_csv["x"],
            posiciones_csv["y"],
            marker="s",
            s=110,
            color="#EEEEEE",
            edgecolors="#CCCCCC",
            linewidths=0.5
        )

        ax.scatter(
            seleccion["x"],
            seleccion["y"],
            marker="s",
            s=170,
            color=COLORES[tipo],
            edgecolors="black",
            linewidths=0.5
        )

        for _, fila in seleccion.iterrows():
            ax.text(
                fila["x"],
                fila["y"],
                str(int(fila[tipo])),
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "black"
                    if tipo in [
                        "ON-OFF",
                        "NO_CLASIFICADA"
                    ]
                    else "white"
                )
            )

        if MOSTRAR_IDS:
            unidades_tipo = tabla_mapa[
                tabla_mapa["tipo_funcional"] == tipo
            ]

            for (x, y), grupo in unidades_tipo.groupby(
                ["x", "y"]
            ):
                texto = ", ".join(
                    grupo["unit_number"].astype(str)
                )

                ax.annotate(
                    texto,
                    xy=(x, y),
                    xytext=(5, 7),
                    textcoords="offset points",
                    fontsize=6,
                    color="black"
                )

        n_unidades = int(seleccion[tipo].sum())

        ax.set_title(
            f"{nombre_registro} — {ETIQUETAS[tipo]}\n"
            f"{n_unidades} unidades en "
            f"{len(seleccion)} ubicaciones",
            pad=15
        )

        formato_mapa(ax, limites)

        ax.legend(
            handles=[
                Patch(
                    facecolor=COLORES[tipo],
                    edgecolor="black",
                    label="Número = unidades de esta categoría"
                ),
                Patch(
                    facecolor="#EEEEEE",
                    edgecolor="#CCCCCC",
                    label="Posición de referencia del CSV"
                ),
            ],
            loc="upper left",
            bbox_to_anchor=(1.02, 1)
        )

        fig.tight_layout()

        nombre_tipo = tipo.replace("-", "_")

        guardar_figura(
            fig,
            carpeta_registro
            / f"mapa_{nombre_tipo}_PI.png"
        )


# ======================================================================
# 7. ANALIZAR UN REGISTRO
# ======================================================================

def analizar_registro(registro, rutas, coordenadas):
    carpeta_registro = (
        CARPETA_SALIDA / f"registro_{registro}"
    )

    carpeta_registro.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print(f"MR-0691 — REGISTRO {registro}")
    print("=" * 70)

    eventos_on, eventos_off = cargar_eventos(
        rutas["eventos"]
    )

    spikes_dict, unidades_hdf5 = cargar_spikes(
        rutas["hdf5"],
        carpeta_registro
    )

    unidades = sorted(
        set(spikes_dict).intersection(coordenadas.index)
    )

    sin_coordenadas = sorted(
        set(spikes_dict) - set(coordenadas.index)
    )

    coordenadas_sin_hdf5 = sorted(
        set(coordenadas.index) - unidades_hdf5
    )

    pd.DataFrame({
        "unit_number": sin_coordenadas
    }).to_csv(
        carpeta_registro
        / "unidades_hdf5_sin_coordenadas.csv",
        index=False
    )

    pd.DataFrame({
        "unit_number": coordenadas_sin_hdf5
    }).to_csv(
        carpeta_registro
        / "unidades_coordenadas_sin_hdf5.csv",
        index=False
    )

    print(f"Unidades comunes: {len(unidades)}")
    print(
        "Unidades que superan el filtro sin coordenadas:",
        len(sin_coordenadas)
    )

    if not unidades:
        raise ValueError(
            f"Registro {registro}: no hay unidades comunes "
            "entre HDF5 y coordenadas."
        )

    resultados = []

    for unidad in unidades:
        spikes = spikes_dict[unidad]

        n_on = contar_spikes_en_eventos(
            spikes,
            eventos_on
        )

        n_off = contar_spikes_en_eventos(
            spikes,
            eventos_off
        )

        denominador = n_on + n_off

        pi = (
            (n_on - n_off) / denominador
            if denominador > 0
            else np.nan
        )

        resultados.append({
            "registro": registro,
            "unit_number": unidad,
            "n_spikes_total": len(spikes),
            "spikes_ON": n_on,
            "spikes_OFF": n_off,
            "PI": pi,
            "tipo_funcional": clasificar_pi(pi),
        })

    tabla_pi = pd.DataFrame(resultados)

    tabla_mapa = tabla_pi.merge(
        coordenadas.reset_index(),
        on="unit_number",
        how="left",
        validate="one_to_one"
    )

    tabla_mapa.to_csv(
        carpeta_registro
        / "clasificacion_funcional_PI_con_coordenadas.csv",
        index=False
    )

    conteo_tipos = (
        tabla_mapa["tipo_funcional"]
        .value_counts()
        .reindex(ORDEN_TIPOS, fill_value=0)
    )

    print("\nClasificación preliminar:")
    print(conteo_tipos.to_string())

    generar_mapas(
        tabla_mapa,
        coordenadas,
        carpeta_registro,
        registro
    )

    resumen = {
        "registro": registro,
        "n_unidades": len(tabla_mapa),
    }

    for tipo in ORDEN_TIPOS:
        resumen[tipo] = int(conteo_tipos[tipo])

    return tabla_mapa, resumen


# ======================================================================
# 8. EJECUTAR TODOS LOS REGISTROS SELECCIONADOS
# ======================================================================

def main():
    if SAMPLING_RATE <= 0:
        raise ValueError(
            "SAMPLING_RATE debe ser positivo."
        )

    if not 0 < UMBRAL_PI < 1:
        raise ValueError(
            "UMBRAL_PI debe estar entre 0 y 1."
        )

    if not REGISTROS_A_ANALIZAR:
        raise ValueError(
            "No se seleccionó ningún registro."
        )

    if len(set(REGISTROS_A_ANALIZAR)) != len(
        REGISTROS_A_ANALIZAR
    ):
        raise ValueError(
            "Hay registros repetidos en REGISTROS_A_ANALIZAR."
        )

    archivos = [ARCHIVO_COORDENADAS]

    for registro in REGISTROS_A_ANALIZAR:
        if registro not in REGISTROS:
            raise ValueError(
                f"Registro no configurado: {registro}"
            )

        archivos.extend([
            REGISTROS[registro]["hdf5"],
            REGISTROS[registro]["eventos"],
        ])

    validar_archivos(archivos)

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    coordenadas = cargar_coordenadas()

    print(
        "\nUnidades con coordenadas compartidas válidas:",
        len(coordenadas)
    )

    tablas_globales = []
    resumenes = []

    for registro in REGISTROS_A_ANALIZAR:
        tabla, resumen = analizar_registro(
            registro,
            REGISTROS[registro],
            coordenadas
        )

        tablas_globales.append(tabla)
        resumenes.append(resumen)

    tabla_global = pd.concat(
        tablas_globales,
        ignore_index=True
    )

    tabla_global.to_csv(
        CARPETA_SALIDA
        / "clasificacion_todos_los_registros.csv",
        index=False
    )

    resumen_global = pd.DataFrame(resumenes)

    resumen_global.to_csv(
        CARPETA_SALIDA
        / "resumen_clasificacion_por_registro.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)

    print(resumen_global.to_string(index=False))

    print(
        "\nResultados guardados en:",
        CARPETA_SALIDA.resolve()
    )

    print(
        "\nImportante: la categoría candidata ON-OFF "
        "corresponde a PI intermedio; no representa "
        "una respuesta evocada validada."
    )


if __name__ == "__main__":
    main()