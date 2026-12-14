import re
from pathlib import Path
from itertools import combinations

import h5py
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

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
        "hdf5": BASE / "MR-0654-t1" /"sorting"/ "MR-0654-t1_datos0002.result.curated.hdf5",
        "eventos": BASE / "MR-0654-t1" /"sync" / "datos0002" / "event_list_MR-0654-t1_datos0002_chirp.csv",
    },
    "04": {
        "hdf5": BASE / "MR-0654-t1" /"sorting"/ "MR-0654-t1_datos0004.result.curated.hdf5",
        "eventos": BASE / "MR-0654-t1" /"sync" / "datos0004" / "event_list_MR-0654-t1_datos0004_chirp.csv",
    },
    "06": {
        "hdf5": BASE / "MR-0654-t1" /"sorting"/ "MR-0654-t1_datos0006.result.curated.hdf5",
        "eventos": BASE / "MR-0654-t1" /"sync" / "datos0006" /"event_list_MR-0654-t1_datos0006_chirp.csv",
    },
}

ARCHIVO_COORDENADAS = BASE / "MR-0654-t1" / "datos0006_unit_coordinates.csv"

SAMPLING_RATE = 20000
DT_MS = 10

MIN_SPIKES_TOTAL = 20
MIN_SPIKES_POR_REPETICION = 2
MIN_REPETICIONES_VALIDAS = 2

EXCLUIR_MISMO_ELECTRODO = True

TIPOS_EVENTO = [
    "ON", "OFF", "FREQ", "AMP",
    "adap_0", "adap_1", "adap_2",
]

# False: usa todas las repeticiones disponibles en cada registro.
# True: conserva solo etiquetas repetition_name comunes a los tres.
SOLO_REPETICIONES_COMUNES = False

COLORES = {
    "02": "#D85C9D",
    "04": "#8B66C2",
    "06": "#269C99",
}

DT_MUESTRAS = int(round(DT_MS * SAMPLING_RATE / 1000))

if DT_MUESTRAS < 1:
    raise ValueError("DT_MS equivale a menos de una muestra.")

SALIDA = BASE / f"resultados_STTC_tres_registros_dt{DT_MS}ms"
SALIDA.mkdir(parents=True, exist_ok=True)

COMPARACIONES = SALIDA / "comparaciones"
COMPARACIONES.mkdir(exist_ok=True)


# ============================================================
# CARGA Y VALIDACIÓN
# ============================================================

def numero_unidad(nombre):
    coincidencia = re.search(r"(\d+)$", str(nombre))
    if coincidencia is None:
        raise ValueError(
            f"No se pudo extraer el número de unidad: {nombre}"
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
        "start_event", "end_event",
        "subevent_name", "repetition_name",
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
                f"{ruta.name}: {columna} debe estar en "
                "muestras enteras."
            )

        tabla[columna] = valores.astype(np.int64)

    for columna in ["subevent_name", "repetition_name"]:
        tabla[columna] = tabla[columna].astype(str).str.strip()

    tabla = tabla[
        (tabla["start_event"] >= 0)
        & (tabla["end_event"] > tabla["start_event"])
        & tabla["subevent_name"].isin(TIPOS_EVENTO)
    ].copy()

    tabla = tabla.sort_values("start_event").reset_index(drop=True)

    if tabla.empty:
        raise ValueError(f"{ruta.name}: no hay eventos válidos.")

    inicios = tabla["start_event"].to_numpy()
    finales = tabla["end_event"].to_numpy()

    if len(tabla) > 1 and np.any(
        inicios[1:] < np.maximum.accumulate(finales)[:-1]
    ):
        raise ValueError(
            f"{ruta.name}: hay eventos solapados o duplicados."
        )

    if "start_event_sec" in tabla.columns:
        segundos = pd.to_numeric(
            tabla["start_event_sec"], errors="coerce"
        ).to_numpy()

        validos = np.isfinite(segundos)

        if validos.any() and not np.allclose(
            inicios[validos] / SAMPLING_RATE,
            segundos[validos],
            atol=2 / SAMPLING_RATE,
            rtol=0,
        ):
            raise ValueError(
                f"{ruta.name}: los tiempos no concuerdan "
                "con SAMPLING_RATE. Revisa escala y origen temporal."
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
                    f"{ruta.name}, {nombre}: se esperan "
                    "timestamps en muestras enteras."
                )

            spikes = np.unique(valores.astype(np.int64))

            if len(spikes) >= MIN_SPIKES_TOTAL:
                if unidad in resultado:
                    raise ValueError(
                        f"Identificador de unidad duplicado: {unidad}"
                    )
                resultado[unidad] = spikes

    return resultado


# ============================================================
# FUNCIONES STTC
# ============================================================

def proporcion_spikes_cercanos(spikes_a, spikes_b, dt):
    if len(spikes_a) == 0 or len(spikes_b) == 0:
        return np.nan

    indices = np.searchsorted(spikes_b, spikes_a)

    distancia_derecha = np.full(len(spikes_a), np.inf)
    mascara = indices < len(spikes_b)

    distancia_derecha[mascara] = np.abs(
        spikes_a[mascara] - spikes_b[indices[mascara]]
    )

    distancia_izquierda = np.full(len(spikes_a), np.inf)
    mascara = indices > 0

    distancia_izquierda[mascara] = np.abs(
        spikes_a[mascara] - spikes_b[indices[mascara] - 1]
    )

    return float(np.mean(
        np.minimum(
            distancia_derecha, distancia_izquierda
        ) <= dt
    ))


def proporcion_tiempo_cubierto(spikes, inicio, fin, dt):
    if len(spikes) == 0 or fin <= inicio:
        return 0.0

    izquierdas = np.maximum(spikes - dt, inicio)
    derechas = np.minimum(spikes + dt, fin)

    # Longitud de la unión de intervalos, sin contar solapamientos.
    maximos_previos = np.maximum.accumulate(derechas)
    limites_previos = np.concatenate(
        ([inicio], maximos_previos[:-1])
    )

    longitudes_nuevas = np.maximum(
        0,
        derechas - np.maximum(izquierdas, limites_previos),
    )

    return float(longitudes_nuevas.sum() / (fin - inicio))


def termino_sttc(p, t):
    denominador = 1.0 - p * t

    # Caso límite P=T=1.
    if denominador == 0.0:
        return 1.0

    return (p - t) / denominador


def calcular_sttc_segmentos(spikes_a, spikes_b, ta, tb):
    # Los segmentos ya están recortados al evento y ordenados.
    if len(spikes_a) == 0 or len(spikes_b) == 0:
        return np.nan

    pa = proporcion_spikes_cercanos(
        spikes_a, spikes_b, DT_MUESTRAS
    )
    pb = proporcion_spikes_cercanos(
        spikes_b, spikes_a, DT_MUESTRAS
    )

    return 0.5 * (
        termino_sttc(pa, tb) + termino_sttc(pb, ta)
    )


# ============================================================
# ESTADÍSTICAS Y GRÁFICOS
# ============================================================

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
        or pares["sttc"].nunique() < 2
    ):
        return resultado

    rho, p_rho = spearmanr(
        pares["distancia"], pares["sttc"]
    )
    r, p_r = pearsonr(
        pares["distancia"], pares["sttc"]
    )

    resultado.update({
        "spearman_rho": rho,
        "spearman_p_nominal": p_rho,
        "pearson_r": r,
        "pearson_p_nominal": p_r,
    })

    return resultado


def dibujar_panel(ax, contenido, registro, evento):
    ax.set_title(f"Registro {registro} — {evento}")
    ax.set_xlabel("Distancia espacial (unidades del CSV)")
    ax.set_ylabel(f"STTC promedio (Δt = {DT_MS} ms)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.grid(alpha=0.25)

    if contenido is None:
        ax.text(
            0.5, 0.5, "Sin pares válidos",
            transform=ax.transAxes,
            ha="center", va="center",
        )
        return

    pares = contenido["pares"]
    rho = contenido["estadisticas"]["spearman_rho"]

    ax.scatter(
        pares["distancia"], pares["sttc"],
        s=10, alpha=0.25,
        color=COLORES[registro],
        edgecolors="none",
        rasterized=True,
    )

    if len(pares) >= 2 and pares["distancia"].nunique() >= 2:
        coef = np.polyfit(
            pares["distancia"], pares["sttc"], 1
        )
        x = np.linspace(
            pares["distancia"].min(),
            pares["distancia"].max(), 200,
        )
        ax.plot(
            x, np.polyval(coef, x),
            color="crimson", linewidth=2,
            label="Ajuste lineal orientativo",
        )
        ax.legend(loc="lower left", fontsize=8)

    texto_rho = f"{rho:.3f}" if np.isfinite(rho) else "no definido"

    ax.text(
        0.98, 0.97,
        f"Pares: {len(pares)}\nSpearman ρ: {texto_rho}",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9,
        bbox=dict(
            facecolor="white", edgecolor="none", alpha=0.85
        ),
    )


# ============================================================
# 1. VERIFICAR Y CARGAR ARCHIVOS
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
                tabla.loc[
                    tabla["subevent_name"] == tipo,
                    "repetition_name",
                ]
            )
            for tabla in eventos_por_registro.values()
        ]

        comunes = set.intersection(*conjuntos)

        for registro, tabla in eventos_por_registro.items():
            conservar = (
                (tabla["subevent_name"] != tipo)
                | tabla["repetition_name"].isin(comunes)
            )
            eventos_por_registro[registro] = (
                tabla.loc[conservar].copy()
            )

print(f"Coordenadas: {len(coordenadas)} unidades")
print(f"Frecuencia asumida: {SAMPLING_RATE} Hz")
print(f"STTC: ±{DT_MS} ms = ±{DT_MUESTRAS} muestras")
print(
    "Se asume que cada HDF5 y su CSV de eventos "
    "comparten el mismo origen temporal."
)

resultados = {}
resumen = []


# ============================================================
# 2. CALCULAR STTC POR REGISTRO Y EVENTO
# ============================================================

for registro, configuracion in REGISTROS.items():
    print("\n" + "=" * 65)
    print(f"REGISTRO {registro}")
    print("=" * 65)

    carpeta = SALIDA / f"registro_{registro}"
    carpeta.mkdir(exist_ok=True)

    spikes_dict = cargar_spikes(configuracion["hdf5"])
    eventos = eventos_por_registro[registro]

    unidades = sorted(
        set(spikes_dict).intersection(coordenadas.index)
    )

    print(f"Unidades con suficientes spikes: {len(spikes_dict)}")
    print(f"Unidades con coordenadas: {len(unidades)}")

    faltantes = set(spikes_dict) - set(coordenadas.index)
    if faltantes:
        print(
            f"Se omiten {len(faltantes)} unidades sin coordenadas."
        )

    if len(unidades) < 2:
        print("Menos de dos unidades disponibles. Se omite.")
        continue

    # Geometría compartida por todos los eventos del registro.
    geometria_pares = []

    for unidad_a, unidad_b in combinations(unidades, 2):
        a = coordenadas.loc[unidad_a]
        b = coordenadas.loc[unidad_b]

        if (
            EXCLUIR_MISMO_ELECTRODO
            and a["electrode"] == b["electrode"]
        ):
            continue

        geometria_pares.append({
            "unit_a": unidad_a,
            "unit_b": unidad_b,
            "electrode_a": a["electrode"],
            "electrode_b": b["electrode"],
            "x_a": a["x"],
            "y_a": a["y"],
            "x_b": b["x"],
            "y_b": b["y"],
            "distancia": np.hypot(
                a["x"] - b["x"], a["y"] - b["y"]
            ),
        })

    for tipo in TIPOS_EVENTO:
        eventos_tipo = eventos[
            eventos["subevent_name"] == tipo
        ].sort_values("start_event")

        if eventos_tipo.empty:
            print(f"{tipo}: sin eventos.")
            continue

        ventanas = [
            (int(fila.start_event), int(fila.end_event))
            for fila in eventos_tipo.itertuples(index=False)
        ]

        duraciones = np.array(
            [fin - inicio for inicio, fin in ventanas],
            dtype=float,
        )

        # Precalcular segmentos y cobertura temporal por unidad.
        segmentos = {}
        coberturas = {}

        for unidad in unidades:
            spikes = spikes_dict[unidad]
            segmentos_unidad = []
            coberturas_unidad = []

            for inicio, fin in ventanas:
                izquierda = np.searchsorted(
                    spikes, inicio, side="left"
                )
                derecha = np.searchsorted(
                    spikes, fin, side="left"
                )

                segmento = spikes[izquierda:derecha]
                segmentos_unidad.append(segmento)

                coberturas_unidad.append(
                    proporcion_tiempo_cubierto(
                        segmento, inicio, fin, DT_MUESTRAS
                    )
                )

            segmentos[unidad] = segmentos_unidad
            coberturas[unidad] = coberturas_unidad

        filas = []
        n_candidatos = len(geometria_pares)

        print(f"\n{tipo}: {len(ventanas)} eventos, "
              f"{n_candidatos} pares candidatos")

        for indice_par, geometria in enumerate(geometria_pares, 1):
            unidad_a = geometria["unit_a"]
            unidad_b = geometria["unit_b"]

            valores = []
            pesos = []

            for indice_evento in range(len(ventanas)):
                a = segmentos[unidad_a][indice_evento]
                b = segmentos[unidad_b][indice_evento]

                if (
                    len(a) < MIN_SPIKES_POR_REPETICION
                    or len(b) < MIN_SPIKES_POR_REPETICION
                ):
                    continue

                valor = calcular_sttc_segmentos(
                    a, b,
                    coberturas[unidad_a][indice_evento],
                    coberturas[unidad_b][indice_evento],
                )

                if np.isfinite(valor):
                    valores.append(valor)
                    pesos.append(duraciones[indice_evento])

            if len(valores) >= MIN_REPETICIONES_VALIDAS:
                filas.append({
                    "registro": registro,
                    "evento": tipo,
                    "dt_ms": DT_MS,
                    **geometria,
                    "sttc": np.average(valores, weights=pesos),
                    "n_repeticiones_validas": len(valores),
                    "duracion_valida_s": sum(pesos) / SAMPLING_RATE,
                })

            if indice_par % 10000 == 0:
                print(
                    f"  Procesados {indice_par}/{n_candidatos} pares"
                )

        del segmentos, coberturas

        pares = pd.DataFrame(filas)

        if pares.empty:
            print(f"{tipo}: sin pares que superen los filtros.")
            continue

        estadisticas = estadisticas_distancia(pares)

        pares.to_csv(
            carpeta / f"sttc_distancia_{tipo}_dt{DT_MS}ms.csv",
            index=False,
        )

        resultados[(registro, tipo)] = {
            "pares": pares,
            "estadisticas": estadisticas,
        }

        unidades_validas = set(pares["unit_a"]) | set(pares["unit_b"])

        resumen.append({
            "registro": registro,
            "evento": tipo,
            "dt_ms": DT_MS,
            "n_eventos": len(ventanas),
            "n_unidades_candidatas": len(unidades),
            "n_unidades_en_pares_validos": len(unidades_validas),
            "n_pares": len(pares),
            "duracion_eventos_s": duraciones.sum() / SAMPLING_RATE,
            "repeticiones_validas_media": (
                pares["n_repeticiones_validas"].mean()
            ),
            "duracion_valida_media_s": (
                pares["duracion_valida_s"].mean()
            ),
            "sttc_media": pares["sttc"].mean(),
            "sttc_mediana": pares["sttc"].median(),
            **estadisticas,
        })

        print(
            f"  Pares válidos: {len(pares)} | "
            f"STTC media: {pares['sttc'].mean():.4f} | "
            f"Spearman ρ: {estadisticas['spearman_rho']:.3f}"
        )

    del spikes_dict


if not resumen:
    raise ValueError(
        "No se generaron resultados. Revisa eventos, "
        "timestamps, unidades y filtros."
    )


# ============================================================
# 3. GUARDAR RESÚMENES
# ============================================================

tabla_resumen = pd.DataFrame(resumen)

tabla_resumen.to_csv(
    SALIDA / "resumen_STTC_tres_registros_por_evento.csv",
    index=False,
)

for registro in REGISTROS:
    tabla = tabla_resumen[
        tabla_resumen["registro"] == registro
    ]

    if not tabla.empty:
        tabla.to_csv(
            SALIDA / f"registro_{registro}" / "resumen_eventos.csv",
            index=False,
        )


# ============================================================
# 4. IMÁGENES INDIVIDUALES Y COMPARATIVAS
# ============================================================

for tipo in TIPOS_EVENTO:
    disponibles = {
        registro: resultados[(registro, tipo)]
        for registro in REGISTROS
        if (registro, tipo) in resultados
    }

    if not disponibles:
        continue

    x_max = max(
        contenido["pares"]["distancia"].max()
        for contenido in disponibles.values()
    )

    y_min = min(
        0.0,
        min(
            contenido["pares"]["sttc"].min()
            for contenido in disponibles.values()
        ),
    )
    y_max = max(
        0.0,
        max(
            contenido["pares"]["sttc"].max()
            for contenido in disponibles.values()
        ),
    )

    margen = max(0.02, 0.05 * (y_max - y_min))
    limites_x = (0, x_max * 1.03 if x_max > 0 else 1)
    limites_y = (
        max(-1, y_min - margen),
        min(1, y_max + margen),
    )

    for registro, contenido in disponibles.items():
        fig, ax = plt.subplots(figsize=(8, 5.5))

        dibujar_panel(ax, contenido, registro, tipo)
        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)

        fig.tight_layout()
        fig.savefig(
            SALIDA / f"registro_{registro}"
            / f"sttc_distancia_{tipo}_dt{DT_MS}ms.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    fig, ejes = plt.subplots(
        1, 3,
        figsize=(18, 5),
        sharex=True,
        sharey=True,
    )

    for ax, registro in zip(ejes, REGISTROS):
        dibujar_panel(
            ax, disponibles.get(registro), registro, tipo
        )
        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)

    fig.suptitle(
        f"Comparación STTC — evento {tipo} — Δt = {DT_MS} ms"
    )
    fig.tight_layout()
    fig.savefig(
        COMPARACIONES / f"comparacion_STTC_{tipo}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 5. COMPARACIÓN DE MÉTRICAS ENTRE REGISTROS
# ============================================================

eventos_presentes = [
    tipo for tipo in TIPOS_EVENTO
    if tipo in set(tabla_resumen["evento"])
]

for metrica, etiqueta, nombre in [
    (
        "spearman_rho",
        "Spearman ρ: distancia frente a STTC",
        "comparacion_spearman",
    ),
    (
        "sttc_media",
        "STTC media de los pares válidos",
        "comparacion_STTC_media",
    ),
    (
        "sttc_mediana",
        "STTC mediana de los pares válidos",
        "comparacion_STTC_mediana",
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
        ax.bar(
            x + (indice - 1) * ancho,
            tabla[registro].to_numpy(dtype=float),
            width=ancho,
            color=COLORES[registro],
            label=f"Registro {registro}",
            edgecolor="white",
        )

    ax.set_xticks(x, tabla.index)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Evento")
    ax.set_ylabel(etiqueta)
    ax.set_title(f"Comparación entre registros — Δt = {DT_MS} ms")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        COMPARACIONES / f"{nombre}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    tabla.to_csv(COMPARACIONES / f"{nombre}.csv")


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
            "n_eventos",
            "n_pares",
            "repeticiones_validas_media",
            "sttc_media",
            "sttc_mediana",
            "spearman_rho",
        ]
    ].to_string(index=False)
)

print(
    "\nLos p guardados son nominales: los pares comparten "
    "unidades y no son observaciones independientes."
)
print(
    "El STTC de cada par promedia solo las repeticiones "
    "que superan los filtros de actividad. Revisa cuántas "
    "repeticiones válidas tiene cada grupo antes de comparar."
)
print(
    "Los registros se analizan por separado. No se mezclan "
    "spikes de grabaciones realizadas en momentos distintos."
)
print(f"\nImágenes y CSV guardados en:\n{SALIDA}")
print("No se muestran ni se abren ventanas de gráficos.")