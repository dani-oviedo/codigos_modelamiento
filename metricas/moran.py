import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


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
MIN_SPIKES_TOTAL = 20
EXCLUIR_MISMO_ELECTRODO = True

TIPOS_EVENTO = [
    "ON", "OFF", "FREQ", "AMP",
    "adap_0", "adap_1", "adap_2",
]

# Moran: vecindad de los K electrodos más cercanos.
# Se simetriza: dos sitios son vecinos si cualquiera elige al otro.
K_VECINOS = 4

N_PERMUTACIONES = 999
SEMILLA = 2026

# Solo filtra etiquetas de repetición; no iguala sus duraciones.
SOLO_REPETICIONES_COMUNES = False

COLORES = {
    "02": "#D85C9D",
    "04": "#8B66C2",
    "06": "#269C99",
}

SALIDA = BASE / "resultados_actividad_espacial"
SALIDA.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEMILLA)


# ============================================================
# CARGA Y VALIDACIÓN
# ============================================================

def numero_unidad(nombre):
    coincidencia = re.search(r"(\d+)$", str(nombre))
    if coincidencia is None:
        raise ValueError(f"Nombre de unidad no reconocido: {nombre}")
    return int(coincidencia.group(1))


def cargar_coordenadas(ruta):
    tabla = pd.read_csv(ruta)
    requeridas = {"Unit", "electrode", "x", "y"}

    if not requeridas.issubset(tabla.columns):
        raise ValueError(
            f"Faltan columnas: {requeridas - set(tabla.columns)}"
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
            "Una unidad tiene varias asignaciones espaciales."
        )

    por_electrodo = tabla.groupby("electrode")[["x", "y"]].nunique()
    if (por_electrodo > 1).any().any():
        raise ValueError(
            "Un mismo electrodo tiene coordenadas contradictorias."
        )

    return tabla.set_index("unit_number")


def cargar_eventos(ruta):
    tabla = pd.read_csv(ruta)

    requeridas = [
        "start_event", "end_event",
        "subevent_name", "repetition_name",
    ]

    faltantes = set(requeridas) - set(tabla.columns)
    if faltantes:
        raise ValueError(f"{ruta.name}: faltan {faltantes}")

    tabla = tabla.dropna(subset=requeridas).copy()

    for columna in ["start_event", "end_event"]:
        valores = pd.to_numeric(tabla[columna], errors="raise")

        if (
            not np.isfinite(valores).all()
            or not (valores == np.floor(valores)).all()
        ):
            raise ValueError(
                f"{ruta.name}: timestamps no enteros o no finitos."
            )

        tabla[columna] = valores.astype(np.int64)

    for columna in ["subevent_name", "repetition_name"]:
        tabla[columna] = tabla[columna].astype(str).str.strip()

    tabla = tabla[
        (tabla["start_event"] >= 0)
        & (tabla["end_event"] > tabla["start_event"])
        & tabla["subevent_name"].isin(TIPOS_EVENTO)
    ].sort_values("start_event").reset_index(drop=True)

    if tabla.empty:
        raise ValueError(f"{ruta.name}: no hay eventos válidos.")

    inicios = tabla["start_event"].to_numpy()
    finales = tabla["end_event"].to_numpy()

    if len(tabla) > 1 and np.any(
        inicios[1:] < np.maximum.accumulate(finales)[:-1]
    ):
        raise ValueError(f"{ruta.name}: eventos solapados o duplicados.")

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
                f"{ruta.name}: revisa SAMPLING_RATE y origen temporal."
            )

    return tabla


def cargar_spikes(ruta):
    resultado = {}

    with h5py.File(ruta, "r") as archivo:
        if "spiketimes" not in archivo:
            raise KeyError(f"{ruta.name}: falta el grupo spiketimes.")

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
                    f"{ruta.name}, {nombre}: se esperan muestras enteras."
                )

            spikes = np.unique(valores.astype(np.int64))

            if len(spikes) >= MIN_SPIKES_TOTAL:
                if unidad in resultado:
                    raise ValueError(f"Unidad duplicada: {unidad}")
                resultado[unidad] = spikes

    return resultado


# ============================================================
# ACTIVIDAD Y MORAN
# ============================================================

def contar_eventos(spikes, inicios, finales):
    return (
        np.searchsorted(spikes, finales, side="left")
        - np.searchsorted(spikes, inicios, side="left")
    )


def construir_vecindad(xy):
    n = len(xy)
    distancias = cdist(xy, xy)
    np.fill_diagonal(distancias, np.inf)

    k = min(K_VECINOS, n - 1)
    orden = np.argsort(distancias, axis=1, kind="stable")[:, :k]

    w = np.zeros((n, n), dtype=float)
    w[np.arange(n)[:, None], orden] = 1.0
    w = np.maximum(w, w.T)
    np.fill_diagonal(w, 0)

    return w


def prueba_moran(valores, w):
    n = len(valores)

    if n < 3 or w.sum() == 0:
        return np.nan, np.nan, np.array([])

    z = valores - valores.mean()
    denominador = np.dot(z, z)

    if denominador == 0:
        return np.nan, np.nan, np.array([])

    filas, columnas = np.nonzero(w)
    pesos = w[filas, columnas]
    factor = n / w.sum() / denominador

    def estadistico(vector):
        return factor * np.sum(
            pesos * vector[filas] * vector[columnas]
        )

    observado = estadistico(z)

    nulos = np.array([
        estadistico(rng.permutation(z))
        for _ in range(N_PERMUTACIONES)
    ])

    esperado = -1.0 / (n - 1)

    # Bilateral: desviación respecto a la esperanza bajo permutación.
    p = (
        1 + np.sum(
            np.abs(nulos - esperado)
            >= np.abs(observado - esperado) - 1e-12
        )
    ) / (N_PERMUTACIONES + 1)

    return observado, p, nulos


def ajustar_bh(valores):
    valores = np.asarray(valores, dtype=float)
    resultado = np.full(len(valores), np.nan)
    validos = np.flatnonzero(np.isfinite(valores))

    if len(validos) == 0:
        return resultado

    orden = validos[np.argsort(valores[validos])]
    m = len(orden)
    ajustados = valores[orden] * m / np.arange(1, m + 1)
    ajustados = np.minimum.accumulate(ajustados[::-1])[::-1]
    resultado[orden] = np.minimum(ajustados, 1)

    return resultado


# ============================================================
# VERIFICAR ARCHIVOS
# ============================================================

for ruta in [
    ARCHIVO_COORDENADAS,
    *[
        ruta
        for configuracion in REGISTROS.values()
        for ruta in configuracion.values()
    ],
]:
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
            set(tabla.loc[
                tabla["subevent_name"] == tipo,
                "repetition_name",
            ])
            for tabla in eventos_por_registro.values()
        ]
        comunes = set.intersection(*conjuntos)

        for registro, tabla in eventos_por_registro.items():
            eventos_por_registro[registro] = tabla[
                (tabla["subevent_name"] != tipo)
                | tabla["repetition_name"].isin(comunes)
            ].copy()

print("Se asumen timestamps HDF5 en muestras a", SAMPLING_RATE, "Hz.")
print("Cada HDF5 debe compartir origen temporal con su CSV de eventos.")

resultados = {}
resumen = []


# ============================================================
# ANALIZAR LOS REGISTROS
# ============================================================

for registro, configuracion in REGISTROS.items():
    carpeta = SALIDA / f"registro_{registro}"
    carpeta.mkdir(exist_ok=True)

    spikes_dict = cargar_spikes(configuracion["hdf5"])
    unidades = sorted(set(spikes_dict) & set(coordenadas.index))

    print(f"\nRegistro {registro}: {len(unidades)} unidades disponibles")

    omitidas = len(set(spikes_dict) - set(coordenadas.index))
    if omitidas:
        print(f"Se omiten {omitidas} unidades sin coordenadas.")

    if len(unidades) < 2:
        continue

    for tipo in TIPOS_EVENTO:
        eventos = eventos_por_registro[registro]
        seleccion = eventos[eventos["subevent_name"] == tipo]

        if seleccion.empty:
            continue

        inicios = seleccion["start_event"].to_numpy()
        finales = seleccion["end_event"].to_numpy()
        duraciones = (finales - inicios) / SAMPLING_RATE

        filas_unidades = []
        filas_repeticiones = []

        for unidad in unidades:
            conteos = contar_eventos(
                spikes_dict[unidad], inicios, finales
            )
            tasas = conteos / duraciones
            posicion = coordenadas.loc[unidad]

            filas_unidades.append({
                "registro": registro,
                "evento": tipo,
                "unit_number": unidad,
                "electrode": posicion["electrode"],
                "x": posicion["x"],
                "y": posicion["y"],
                "spikes_evento": int(conteos.sum()),
                "duracion_total_s": duraciones.sum(),
                "tasa_hz": conteos.sum() / duraciones.sum(),
                "n_eventos": len(seleccion),
            })

            for j, fila in enumerate(
                seleccion.itertuples(index=False)
            ):
                filas_repeticiones.append({
                    "registro": registro,
                    "evento": tipo,
                    "unit_number": unidad,
                    "repetition_name": fila.repetition_name,
                    "start_event": int(inicios[j]),
                    "end_event": int(finales[j]),
                    "spikes": int(conteos[j]),
                    "duracion_s": duraciones[j],
                    "tasa_hz": tasas[j],
                })

        tabla_unidades = pd.DataFrame(filas_unidades)

        tabla_unidades.to_csv(
            carpeta / f"actividad_unidades_{tipo}.csv",
            index=False,
        )
        pd.DataFrame(filas_repeticiones).to_csv(
            carpeta / f"actividad_repeticiones_{tipo}.csv",
            index=False,
        )

        # PUNTO 2: DISTANCIA FRENTE A DIFERENCIA DE ACTIVIDAD.
        xy = tabla_unidades[["x", "y"]].to_numpy()
        tasas = tabla_unidades["tasa_hz"].to_numpy()
        ids = tabla_unidades["unit_number"].to_numpy()
        electrodos = tabla_unidades["electrode"].to_numpy()

        ia, ib = np.triu_indices(len(tabla_unidades), k=1)

        if EXCLUIR_MISMO_ELECTRODO:
            mascara = electrodos[ia] != electrodos[ib]
            ia, ib = ia[mascara], ib[mascara]

        distancias = np.linalg.norm(xy[ia] - xy[ib], axis=1)
        diferencias = np.abs(tasas[ia] - tasas[ib])

        pares = pd.DataFrame({
            "registro": registro,
            "evento": tipo,
            "unit_a": ids[ia],
            "unit_b": ids[ib],
            "electrode_a": electrodos[ia],
            "electrode_b": electrodos[ib],
            "distancia": distancias,
            "tasa_a_hz": tasas[ia],
            "tasa_b_hz": tasas[ib],
            "diferencia_hz": diferencias,
        })

        pares.to_csv(
            carpeta / f"distancia_diferencia_{tipo}.csv",
            index=False,
        )

        rho = np.nan
        if (
            len(pares) >= 3
            and np.unique(distancias).size > 1
            and np.unique(diferencias).size > 1
        ):
            rho = float(spearmanr(distancias, diferencias)[0])

        # PUNTO 3: MEDIA POR ELECTRODO Y MORAN.
        tabla_electrodos = (
            tabla_unidades.groupby(
                ["electrode", "x", "y"], as_index=False
            )
            .agg(
                tasa_hz=("tasa_hz", "mean"),
                n_unidades=("unit_number", "size"),
            )
        )

        tabla_electrodos.to_csv(
            carpeta / f"actividad_electrodos_{tipo}.csv",
            index=False,
        )

        if tabla_electrodos[["x", "y"]].duplicated().any():
            raise ValueError(
                "Hay distintos electrodos con la misma posición. "
                "Revisa el CSV antes de calcular Moran."
            )

        n_electrodos = len(tabla_electrodos)
        moran, p_moran, nulos = np.nan, np.nan, np.array([])
        w = None

        if n_electrodos >= 3:
            w = construir_vecindad(
                tabla_electrodos[["x", "y"]].to_numpy()
            )
            moran, p_moran, nulos = prueba_moran(
                tabla_electrodos["tasa_hz"].to_numpy(), w
            )

            pd.DataFrame(
                w,
                index=tabla_electrodos["electrode"],
                columns=tabla_electrodos["electrode"],
            ).to_csv(carpeta / f"vecindad_Moran_{tipo}.csv")

        if len(nulos):
            pd.DataFrame({"Moran_nulo": nulos}).to_csv(
                carpeta / f"permutaciones_Moran_{tipo}.csv",
                index=False,
            )

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.hist(nulos, bins=35, color="#B4A0D4", edgecolor="white")
            ax.axvline(
                moran, color="crimson", linewidth=2,
                label=f"I observado = {moran:.3f}",
            )
            ax.set_xlabel("Índice de Moran bajo permutación")
            ax.set_ylabel("Frecuencia")
            ax.set_title(
                f"{registro} — {tipo}\np bilateral = {p_moran:.4f}"
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                carpeta / f"nulo_Moran_{tipo}.png", dpi=300
            )
            plt.close(fig)

        resultados[(registro, tipo)] = {
            "pares": pares,
            "electrodos": tabla_electrodos,
            "rho": rho,
            "moran": moran,
            "p_moran": p_moran,
        }

        resumen.append({
            "registro": registro,
            "evento": tipo,
            "n_eventos": len(seleccion),
            "duracion_total_s": duraciones.sum(),
            "n_unidades": len(tabla_unidades),
            "n_electrodos": n_electrodos,
            "n_pares": len(pares),
            "tasa_media_unidades_hz": tasas.mean(),
            "spearman_distancia_diferencia": rho,
            "Moran_I": moran,
            "Moran_esperado": (
                -1 / (n_electrodos - 1)
                if n_electrodos >= 3 else np.nan
            ),
            "Moran_p_perm_bilateral": p_moran,
            "k_vecinos": (
                min(K_VECINOS, n_electrodos - 1)
                if n_electrodos >= 3 else np.nan
            ),
            "n_permutaciones": N_PERMUTACIONES,
        })

        print(
            f"{tipo}: rho distancia-diferencia={rho:.3f}; "
            f"Moran={moran:.3f}; p={p_moran:.4f}"
        )

    del spikes_dict


if not resumen:
    raise ValueError("No se generaron resultados.")


# ============================================================
# RESUMEN Y CORRECCIÓN POR COMPARACIONES MÚLTIPLES
# ============================================================

tabla_resumen = pd.DataFrame(resumen)
tabla_resumen["Moran_q_BH"] = ajustar_bh(
    tabla_resumen["Moran_p_perm_bilateral"]
)
tabla_resumen.to_csv(
    SALIDA / "resumen_actividad_espacial.csv", index=False
)


# ============================================================
# GUARDAR GRÁFICOS CON ESCALAS COMUNES POR EVENTO
# ============================================================

comparaciones = SALIDA / "comparaciones"
comparaciones.mkdir(exist_ok=True)

def dibujar_distancia(ax, contenido, registro, tipo):
    ax.set_title(f"Registro {registro} — {tipo}")
    ax.set_xlabel("Distancia (unidades del CSV)")
    ax.set_ylabel("Diferencia absoluta de tasa (Hz)")
    ax.grid(alpha=0.25)

    if contenido is None or contenido["pares"].empty:
        ax.text(
            0.5, 0.5, "Sin pares válidos",
            transform=ax.transAxes, ha="center",
        )
        return

    pares = contenido["pares"]
    ax.scatter(
        pares["distancia"], pares["diferencia_hz"],
        s=8, alpha=0.2, color=COLORES[registro],
        edgecolors="none", rasterized=True,
    )
    rho = contenido["rho"]
    texto = f"{rho:.3f}" if np.isfinite(rho) else "no definido"
    ax.text(
        0.03, 0.97, f"Spearman ρ = {texto}",
        transform=ax.transAxes, va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
    )


def dibujar_mapa(ax, contenido, registro, tipo, norma):
    ax.set_title(f"Registro {registro} — {tipo}")
    ax.set_xlabel("x (unidades del CSV)")
    ax.set_ylabel("y (unidades del CSV)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)

    if contenido is None:
        ax.text(
            0.5, 0.5, "Sin datos",
            transform=ax.transAxes, ha="center",
        )
        return None

    tabla = contenido["electrodos"]
    puntos = ax.scatter(
        tabla["x"], tabla["y"],
        c=tabla["tasa_hz"], cmap="viridis", norm=norma,
        s=75, marker="s", edgecolors="black", linewidths=0.25,
    )

    i = contenido["moran"]
    p = contenido["p_moran"]
    texto = (
        f"Moran I = {i:.3f}; p = {p:.4f}"
        if np.isfinite(i) else "Moran no definido"
    )
    ax.text(
        0.02, 1.02, texto,
        transform=ax.transAxes, fontsize=8,
    )
    return puntos


for tipo in TIPOS_EVENTO:
    disponibles = {
        registro: resultados[(registro, tipo)]
        for registro in REGISTROS
        if (registro, tipo) in resultados
    }

    if not disponibles:
        continue

    vmax = max(
        c["electrodos"]["tasa_hz"].max()
        for c in disponibles.values()
    )
    norma = Normalize(vmin=0, vmax=max(float(vmax), 1e-9))

    pares_validos = [
        c["pares"] for c in disponibles.values()
        if not c["pares"].empty
    ]

    xmax = max(
        (p["distancia"].max() for p in pares_validos), default=1
    )
    ymax = max(
        (p["diferencia_hz"].max() for p in pares_validos), default=1
    )

    limites_x = (0, max(float(xmax) * 1.03, 1))
    limites_y = (0, max(float(ymax) * 1.05, 0.01))

    for registro, contenido in disponibles.items():
        carpeta = SALIDA / f"registro_{registro}"

        fig, ax = plt.subplots(figsize=(8, 5))
        dibujar_distancia(ax, contenido, registro, tipo)
        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)
        fig.tight_layout()
        fig.savefig(
            carpeta / f"distancia_diferencia_{tipo}.png", dpi=300
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 6))
        puntos = dibujar_mapa(ax, contenido, registro, tipo, norma)
        ax.set_xlim(coordenadas["x"].min() - 50,
                    coordenadas["x"].max() + 50)
        ax.set_ylim(coordenadas["y"].min() - 50,
                    coordenadas["y"].max() + 50)
        fig.colorbar(puntos, ax=ax, label="Tasa media por unidad (Hz)")
        fig.tight_layout()
        fig.savefig(carpeta / f"mapa_actividad_{tipo}.png", dpi=300)
        plt.close(fig)

    fig, ejes = plt.subplots(
        1, 3, figsize=(18, 5), sharex=True, sharey=True
    )
    for ax, registro in zip(ejes, REGISTROS):
        dibujar_distancia(ax, disponibles.get(registro), registro, tipo)
        ax.set_xlim(*limites_x)
        ax.set_ylim(*limites_y)
    fig.tight_layout()
    fig.savefig(
        comparaciones / f"distancia_diferencia_{tipo}.png", dpi=300
    )
    plt.close(fig)

    fig, ejes = plt.subplots(
        1, 3, figsize=(17, 6), sharex=True, sharey=True,
        constrained_layout=True,
    )
    puntos = None
    for ax, registro in zip(ejes, REGISTROS):
        actual = dibujar_mapa(
            ax, disponibles.get(registro), registro, tipo, norma
        )
        if actual is not None:
            puntos = actual
        ax.set_xlim(coordenadas["x"].min() - 50,
                    coordenadas["x"].max() + 50)
        ax.set_ylim(coordenadas["y"].min() - 50,
                    coordenadas["y"].max() + 50)

    fig.colorbar(
        puntos, ax=list(ejes),
        label="Tasa media por unidad (Hz)", shrink=0.75,
    )
    fig.savefig(
        comparaciones / f"mapas_actividad_{tipo}.png", dpi=300
    )
    plt.close(fig)


print("\nRESUMEN")
print(tabla_resumen[
    [
        "registro", "evento",
        "spearman_distancia_diferencia",
        "Moran_I", "Moran_p_perm_bilateral", "Moran_q_BH",
    ]
].to_string(index=False))

print(
    "\nSpearman es descriptivo: no se calcula un p suponiendo "
    "que todos los pares sean independientes."
)
print(
    "Moran usa permutación de tasas medias entre electrodos. "
    "La prueba presupone intercambiabilidad espacial bajo la hipótesis nula."
)
print(
    "Un electrodo sin unidades disponibles no se interpreta "
    "como actividad cero: no entra al análisis."
)
print(
    "Los filtros y la composición de unidades pueden variar "
    "entre registros. No se prueba seguimiento de las mismas células."
)
print(f"\nImágenes y CSV guardados en:\n{SALIDA}")