import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr


# ============================================================
# CONFIGURACIÓN
# ============================================================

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

SAMPLING_RATE = 20000
BIN_MS = 10
MIN_SPIKES_TOTAL = 20
MIN_BINS_EVENTO = 5
EXCLUIR_MISMO_ELECTRODO = True

TIPOS_EVENTO = [
    "ON",
    "OFF",
    "FREQ",
    "AMP",
    "adap_0",
    "adap_1",
    "adap_2",
]

# False reproduce el criterio original:
# cada registro utiliza todas sus repeticiones disponibles.
# True utiliza solo etiquetas repetition_name comunes a los tres.
SOLO_REPETICIONES_COMUNES = False

COLORES = {
    "02": "#D85C9D",
    "04": "#8B66C2",
    "06": "#269C99",
}

SALIDA = BASE / "resultados_sincronia_por_evento"
SALIDA.mkdir(parents=True, exist_ok=True)

BIN_MUESTRAS = int(round(BIN_MS * SAMPLING_RATE / 1000))
if BIN_MUESTRAS < 1:
    raise ValueError("El tamaño de bin es menor que una muestra.")

DURACION_BIN_S = BIN_MUESTRAS / SAMPLING_RATE


# ============================================================
# FUNCIONES DE CARGA Y VALIDACIÓN
# ============================================================

def numero_unidad(nombre):
    coincidencia = re.search(r"(\d+)$", str(nombre))
    if coincidencia is None:
        raise ValueError(
            f"No se pudo obtener el número de unidad: {nombre}"
        )
    return int(coincidencia.group(1))


def cargar_coordenadas(ruta):
    tabla = pd.read_csv(ruta)

    requeridas = {"Unit", "electrode", "x", "y"}
    faltantes = requeridas - set(tabla.columns)
    if faltantes:
        raise ValueError(
            f"Faltan columnas en coordenadas: {sorted(faltantes)}"
        )

    tabla["unit_number"] = tabla["Unit"].map(numero_unidad)

    for columna in ["x", "y"]:
        tabla[columna] = pd.to_numeric(
            tabla[columna], errors="raise"
        )

    if tabla[["electrode", "x", "y"]].isna().any().any():
        raise ValueError("Hay coordenadas o electrodos vacíos.")

    if not np.isfinite(tabla[["x", "y"]].to_numpy()).all():
        raise ValueError("Hay coordenadas no finitas.")

    tabla = tabla.drop_duplicates(
        subset=["unit_number", "electrode", "x", "y"]
    )

    if tabla["unit_number"].duplicated().any():
        raise ValueError(
            "Una unidad tiene más de una asignación espacial."
        )

    return tabla.set_index("unit_number")


def cargar_eventos(ruta):
    tabla = pd.read_csv(ruta)

    requeridas = {
        "start_event",
        "end_event",
        "subevent_name",
        "repetition_name",
    }
    faltantes = requeridas - set(tabla.columns)
    if faltantes:
        raise ValueError(
            f"{ruta.name}: faltan columnas {sorted(faltantes)}"
        )

    tabla = tabla.dropna(subset=list(requeridas)).copy()

    for columna in ["start_event", "end_event"]:
        valores = pd.to_numeric(tabla[columna], errors="raise")
        if (
            not np.isfinite(valores).all()
            or not (valores == np.floor(valores)).all()
        ):
            raise ValueError(
                f"{ruta.name}: {columna} debe contener "
                "timestamps enteros en muestras."
            )
        tabla[columna] = valores.astype(np.int64)

    tabla["subevent_name"] = (
        tabla["subevent_name"].astype(str).str.strip()
    )
    tabla["repetition_name"] = (
        tabla["repetition_name"].astype(str).str.strip()
    )

    tabla = tabla[
        (tabla["start_event"] >= 0)
        & (tabla["end_event"] > tabla["start_event"])
        & tabla["subevent_name"].isin(TIPOS_EVENTO)
    ].copy()

    tabla = tabla.sort_values("start_event").reset_index(drop=True)

    if tabla.empty:
        raise ValueError(
            f"{ruta.name}: no hay eventos válidos para analizar."
        )

    # Comprobar que los eventos seleccionados no se solapan.
    inicios = tabla["start_event"].to_numpy()
    finales = tabla["end_event"].to_numpy()

    if len(tabla) > 1 and np.any(
        inicios[1:] < np.maximum.accumulate(finales)[:-1]
    ):
        raise ValueError(
            f"{ruta.name}: hay eventos solapados o duplicados."
        )

    # Si hay tiempos en segundos, verificar la escala temporal.
    if "start_event_sec" in tabla.columns:
        segundos = pd.to_numeric(
            tabla["start_event_sec"], errors="coerce"
        ).to_numpy()
        validos = np.isfinite(segundos)

        if validos.any() and not np.allclose(
            tabla["start_event"].to_numpy()[validos]
            / SAMPLING_RATE,
            segundos[validos],
            atol=2 / SAMPLING_RATE,
            rtol=0,
        ):
            raise ValueError(
                f"{ruta.name}: start_event y start_event_sec "
                "no concuerdan con SAMPLING_RATE. Revisa "
                "la frecuencia de muestreo y el origen temporal."
            )

    return tabla


def cargar_spikes(ruta):
    resultado = {}

    with h5py.File(ruta, "r") as archivo:
        if "spiketimes" not in archivo:
            raise KeyError(
                f"{ruta.name}: no existe el grupo 'spiketimes'."
            )

        for nombre, dataset in archivo["spiketimes"].items():
            if not isinstance(dataset, h5py.Dataset):
                continue

            unidad = numero_unidad(nombre)
            valores = np.asarray(dataset[:]).ravel()
            valores = valores[
                np.isfinite(valores) & (valores >= 0)
            ]

            if not np.all(valores == np.floor(valores)):
                raise ValueError(
                    f"{ruta.name}, {nombre}: los spikes deben "
                    "estar expresados en muestras enteras."
                )

            spikes = np.unique(valores.astype(np.int64))

            if len(spikes) >= MIN_SPIKES_TOTAL:
                if unidad in resultado:
                    raise ValueError(
                        f"Identificador duplicado: {unidad}"
                    )
                resultado[unidad] = spikes

    return resultado


# ============================================================
# FUNCIONES DE ANÁLISIS
# ============================================================

def crear_tren(spikes, ventanas):
    segmentos = []

    for inicio, n_bins in ventanas:
        fin_util = inicio + n_bins * BIN_MUESTRAS

        izquierda = np.searchsorted(spikes, inicio, side="left")
        derecha = np.searchsorted(spikes, fin_util, side="left")

        indices = (
            spikes[izquierda:derecha] - inicio
        ) // BIN_MUESTRAS

        segmentos.append(
            np.bincount(indices, minlength=n_bins).astype(float)
        )

    if not segmentos:
        return np.array([], dtype=float)

    # Las repeticiones se concatenan sin incluir sus intervalos.
    return np.concatenate(segmentos)


def estadisticas_distancia(pares):
    resultado = {
        "spearman_rho": np.nan,
        "spearman_p_nominal": np.nan,
        "pearson_r": np.nan,
        "pearson_p_nominal": np.nan,
    }

    if (
        len(pares) < 3
        or pares["distancia"].nunique() < 2
        or pares["sincronia"].nunique() < 2
    ):
        return resultado

    rho, p_rho = spearmanr(
        pares["distancia"], pares["sincronia"]
    )
    r, p_r = pearsonr(
        pares["distancia"], pares["sincronia"]
    )

    resultado.update({
        "spearman_rho": rho,
        "spearman_p_nominal": p_rho,
        "pearson_r": r,
        "pearson_p_nominal": p_r,
    })

    return resultado


def dibujar_panel(ax, pares, registro, evento, estadisticas):
    ax.set_title(f"Registro {registro} — {evento}")
    ax.set_xlabel("Distancia espacial (unidades del CSV)")
    ax.set_ylabel(f"Correlación de actividad, bins de {BIN_MS} ms")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.grid(alpha=0.25)

    if pares is None or pares.empty:
        ax.text(
            0.5, 0.5, "Sin pares válidos",
            transform=ax.transAxes,
            ha="center", va="center",
        )
        return

    ax.scatter(
        pares["distancia"],
        pares["sincronia"],
        s=10,
        alpha=0.25,
        color=COLORES[registro],
        edgecolors="none",
        rasterized=True,
    )

    if len(pares) >= 2 and pares["distancia"].nunique() >= 2:
        coef = np.polyfit(
            pares["distancia"], pares["sincronia"], 1
        )
        x = np.linspace(
            pares["distancia"].min(),
            pares["distancia"].max(),
            200,
        )

        ax.plot(
            x,
            np.polyval(coef, x),
            color="crimson",
            linewidth=2,
            label="Ajuste lineal orientativo",
        )
        ax.legend(loc="lower left", fontsize=8)

    rho = estadisticas["spearman_rho"]
    rho_texto = f"{rho:.3f}" if np.isfinite(rho) else "no definido"

    ax.text(
        0.98,
        0.97,
        f"Pares: {len(pares)}\nSpearman ρ: {rho_texto}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(
            facecolor="white", edgecolor="none", alpha=0.85
        ),
    )


# ============================================================
# 1. VERIFICAR ARCHIVOS
# ============================================================

archivos = [ARCHIVO_COORDENADAS]
for configuracion in REGISTROS.values():
    archivos.extend([
        configuracion["hdf5"],
        configuracion["eventos"],
    ])

for ruta in archivos:
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró:\n{ruta}")

coordenadas = cargar_coordenadas(ARCHIVO_COORDENADAS)

eventos_por_registro = {
    registro: cargar_eventos(configuracion["eventos"])
    for registro, configuracion in REGISTROS.items()
}

if SOLO_REPETICIONES_COMUNES:
    for tipo in TIPOS_EVENTO:
        conjuntos = [
            set(
                eventos.loc[
                    eventos["subevent_name"] == tipo,
                    "repetition_name",
                ]
            )
            for eventos in eventos_por_registro.values()
        ]

        comunes = set.intersection(*conjuntos)

        for registro, eventos in eventos_por_registro.items():
            conservar = (
                (eventos["subevent_name"] != tipo)
                | eventos["repetition_name"].isin(comunes)
            )
            eventos_por_registro[registro] = (
                eventos.loc[conservar].copy()
            )

print(f"Coordenadas: {len(coordenadas)} unidades")
print(f"Frecuencia asumida: {SAMPLING_RATE} Hz")
print(f"Bins: {BIN_MS} ms ({BIN_MUESTRAS} muestras)")
print(
    "Se asume que cada HDF5 y su CSV de eventos "
    "comparten el mismo origen temporal."
)

resultados = {}
resumen = []


# ============================================================
# 2. ANALIZAR LOS TRES REGISTROS
# ============================================================

for registro, configuracion in REGISTROS.items():
    print("\n" + "=" * 65)
    print(f"REGISTRO {registro}")
    print("=" * 65)

    carpeta_registro = SALIDA / f"registro_{registro}"
    carpeta_registro.mkdir(exist_ok=True)

    spikes_dict = cargar_spikes(configuracion["hdf5"])
    eventos = eventos_por_registro[registro]

    unidades = sorted(
        set(spikes_dict).intersection(coordenadas.index)
    )

    print(f"Unidades con suficientes spikes: {len(spikes_dict)}")
    print(f"Unidades con coordenadas: {len(unidades)}")

    sin_coordenadas = set(spikes_dict) - set(coordenadas.index)
    if sin_coordenadas:
        print(
            f"Se omiten {len(sin_coordenadas)} "
            "unidades sin coordenadas."
        )

    if len(unidades) < 2:
        print("Menos de dos unidades disponibles. Se omite.")
        continue

    for tipo in TIPOS_EVENTO:
        eventos_tipo = eventos[
            eventos["subevent_name"] == tipo
        ].sort_values("start_event")

        ventanas = []

        for fila in eventos_tipo.itertuples(index=False):
            inicio = int(fila.start_event)
            fin = int(fila.end_event)
            n_bins = (fin - inicio) // BIN_MUESTRAS

            if n_bins > 0:
                ventanas.append((inicio, int(n_bins)))

        n_bins_total = sum(n for _, n in ventanas)

        if n_bins_total < MIN_BINS_EVENTO:
            print(f"{tipo}: sin suficiente tiempo útil.")
            continue

        actividad = np.vstack([
            crear_tren(spikes_dict[unidad], ventanas)
            for unidad in unidades
        ])

        mascara_variable = actividad.std(axis=1) > 0
        unidades_evento = np.array(unidades)[mascara_variable]
        actividad = actividad[mascara_variable]

        if len(unidades_evento) < 2:
            print(f"{tipo}: menos de dos unidades con variabilidad.")
            continue

        correlaciones = np.corrcoef(actividad)
        del actividad

        indices_a, indices_b = np.triu_indices(
            len(unidades_evento), k=1
        )

        posiciones = coordenadas.loc[unidades_evento]
        x = posiciones["x"].to_numpy(dtype=float)
        y = posiciones["y"].to_numpy(dtype=float)
        electrodos = posiciones["electrode"].to_numpy()

        valores = correlaciones[indices_a, indices_b]
        conservar = np.isfinite(valores)

        if EXCLUIR_MISMO_ELECTRODO:
            conservar &= (
                electrodos[indices_a] != electrodos[indices_b]
            )

        indices_a = indices_a[conservar]
        indices_b = indices_b[conservar]
        valores = valores[conservar]

        pares = pd.DataFrame({
            "registro": registro,
            "evento": tipo,
            "unit_a": unidades_evento[indices_a],
            "unit_b": unidades_evento[indices_b],
            "electrode_a": electrodos[indices_a],
            "electrode_b": electrodos[indices_b],
            "x_a": x[indices_a],
            "y_a": y[indices_a],
            "x_b": x[indices_b],
            "y_b": y[indices_b],
            "distancia": np.hypot(
                x[indices_a] - x[indices_b],
                y[indices_a] - y[indices_b],
            ),
            "sincronia": valores,
        })

        del correlaciones

        if pares.empty:
            print(f"{tipo}: sin pares válidos.")
            continue

        estadisticas = estadisticas_distancia(pares)

        pares.to_csv(
            carpeta_registro / f"sincronia_distancia_{tipo}.csv",
            index=False,
        )

        resultados[(registro, tipo)] = {
            "pares": pares,
            "estadisticas": estadisticas,
        }

        resumen.append({
            "registro": registro,
            "evento": tipo,
            "n_eventos_csv": len(eventos_tipo),
            "n_eventos_utilizados": len(ventanas),
            "n_unidades": len(unidades_evento),
            "n_pares": len(pares),
            "n_bins": n_bins_total,
            "duracion_acumulada_s": (
                n_bins_total * DURACION_BIN_S
            ),
            "sincronia_media": pares["sincronia"].mean(),
            "sincronia_mediana": pares["sincronia"].median(),
            **estadisticas,
        })

        print(
            f"{tipo}: {len(pares)} pares | "
            f"{n_bins_total * DURACION_BIN_S:.2f} s | "
            f"Spearman ρ = {estadisticas['spearman_rho']:.3f}"
        )

    del spikes_dict


if not resumen:
    raise ValueError(
        "No se generaron resultados. Revisa unidades, "
        "eventos, timestamps y filtros."
    )


# ============================================================
# 3. RESUMEN GLOBAL Y POR REGISTRO
# ============================================================

tabla_resumen = pd.DataFrame(resumen)

tabla_resumen.to_csv(
    SALIDA / "resumen_tres_registros_por_evento.csv",
    index=False,
)

for registro in REGISTROS:
    tabla_registro = tabla_resumen[
        tabla_resumen["registro"] == registro
    ]
    if not tabla_registro.empty:
        tabla_registro.to_csv(
            SALIDA / f"registro_{registro}" / "resumen_eventos.csv",
            index=False,
        )


# ============================================================
# 4. GRÁFICOS INDIVIDUALES Y COMPARACIÓN POR EVENTO
# ============================================================

carpeta_comparaciones = SALIDA / "comparaciones"
carpeta_comparaciones.mkdir(exist_ok=True)

for tipo in TIPOS_EVENTO:
    disponibles = {
        registro: resultados[(registro, tipo)]
        for registro in REGISTROS
        if (registro, tipo) in resultados
    }

    if not disponibles:
        continue

    # Misma escala dentro de cada evento para los tres registros.
    x_max = max(
        contenido["pares"]["distancia"].max()
        for contenido in disponibles.values()
    )

    y_min = min(
        0.0,
        min(
            contenido["pares"]["sincronia"].min()
            for contenido in disponibles.values()
        ),
    )
    y_max = max(
        0.0,
        max(
            contenido["pares"]["sincronia"].max()
            for contenido in disponibles.values()
        ),
    )

    margen = max(0.02, 0.05 * (y_max - y_min))
    limites_x = (0, x_max * 1.03 if x_max > 0 else 1)
    limites_y = (
        max(-1, y_min - margen),
        min(1, y_max + margen),
    )

    # Figuras individuales.
    for registro, contenido in disponibles.items():
        fig, ax = plt.subplots(figsize=(8, 5.5))

        dibujar_panel(
            ax, contenido["pares"], registro,
            tipo, contenido["estadisticas"],
        )

        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)

        fig.tight_layout()
        fig.savefig(
            SALIDA / f"registro_{registro}"
            / f"sincronia_distancia_{tipo}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # Los tres registros en una misma figura.
    fig, ejes = plt.subplots(
        1, 3,
        figsize=(18, 5),
        sharex=True,
        sharey=True,
    )

    for ax, registro in zip(ejes, REGISTROS):
        contenido = disponibles.get(registro)

        dibujar_panel(
            ax,
            contenido["pares"] if contenido else None,
            registro,
            tipo,
            contenido["estadisticas"] if contenido else {},
        )

        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)

    fig.suptitle(f"Comparación de registros — evento {tipo}")
    fig.tight_layout()
    fig.savefig(
        carpeta_comparaciones / f"comparacion_{tipo}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 5. COMPARACIÓN RESUMIDA ENTRE REGISTROS
# ============================================================

eventos_presentes = [
    tipo for tipo in TIPOS_EVENTO
    if tipo in set(tabla_resumen["evento"])
]

for metrica, etiqueta, nombre in [
    (
        "spearman_rho",
        "Spearman ρ: distancia frente a sincronía",
        "comparacion_spearman",
    ),
    (
        "sincronia_media",
        "Correlación de actividad media",
        "comparacion_sincronia_media",
    ),
]:
    tabla = tabla_resumen.pivot(
        index="evento",
        columns="registro",
        values=metrica,
    ).reindex(
        index=eventos_presentes,
        columns=list(REGISTROS),
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(tabla))
    ancho = 0.25

    for indice, registro in enumerate(REGISTROS):
        valores = tabla[registro].to_numpy(dtype=float)
        posiciones = x + (indice - 1) * ancho

        ax.bar(
            posiciones,
            valores,
            width=ancho,
            label=f"Registro {registro}",
            color=COLORES[registro],
            edgecolor="white",
        )

    ax.set_xticks(x, tabla.index)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Evento")
    ax.set_ylabel(etiqueta)
    ax.set_title("Comparación de los registros 02, 04 y 06")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        carpeta_comparaciones / f"{nombre}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    tabla.to_csv(
        carpeta_comparaciones / f"{nombre}.csv"
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 65)
print("RESUMEN FINAL")
print("=" * 65)

print(
    tabla_resumen[
        [
            "registro",
            "evento",
            "n_eventos_utilizados",
            "n_unidades",
            "n_pares",
            "duracion_acumulada_s",
            "sincronia_media",
            "spearman_rho",
        ]
    ].to_string(index=False)
)

print(
    "\nLos valores p guardados son nominales: los pares "
    "comparten unidades y no son observaciones independientes."
)
print(
    "Las comparaciones describen cada población registrada; "
    "no prueban por sí solas cambios en las mismas células."
)
print(
    "Revisa la duración acumulada y el número de eventos "
    "para verificar que la exposición analizada sea comparable."
)
print(f"\nResultados guardados en:\n{SALIDA}")