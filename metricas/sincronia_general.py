import re
from pathlib import Path
from itertools import combinations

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

ARCHIVO_COORDENADAS = BASE / "MR-0655" / "analysis_unit_coordinates_datos0006.csv"

REGISTROS = {
    "02": BASE /  "MR-0655" /"sorting"/ "datos0000.result.curated.raw2.hdf5",
    "04": BASE /  "MR-0655" /"sorting"/"datos0000.result.curated.raw4.hdf5",
    "06": BASE / "MR-0655" /"sorting"/ "datos0000.result.curated.raw6.hdf5",
}

SAMPLING_RATE = 20000
BIN_MS = 10
MIN_SPIKES = 20
EXCLUIR_MISMO_ELECTRODO = True

SALIDA = BASE / "resultados_distancia_registros"
SALIDA.mkdir(parents=True, exist_ok=True)

COLORES = {
    "02": "#D65A9E",
    "04": "#8B65C2",
    "06": "#349B9A",
}

# No asumir unidades físicas de distancia no confirmadas.
ETIQUETA_DISTANCIA = "Distancia espacial (unidades del CSV)"


# ============================================================
# FUNCIONES
# ============================================================

def numero_unidad(nombre):
    coincidencia = re.search(r"(\d+)$", str(nombre))
    if coincidencia is None:
        raise ValueError(
            f"No se pudo extraer el número de unidad de: {nombre}"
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
        raise ValueError("Existen coordenadas o electrodos vacíos.")

    if not np.isfinite(tabla[["x", "y"]].to_numpy()).all():
        raise ValueError("Existen coordenadas no finitas.")

    tabla = tabla.drop_duplicates(
        subset=["unit_number", "electrode", "x", "y"]
    )

    if tabla["unit_number"].duplicated().any():
        raise ValueError(
            "Una misma unidad tiene varias asignaciones espaciales."
        )

    return tabla.set_index("unit_number")


def cargar_spikes(ruta):
    spikes_por_unidad = {}

    with h5py.File(ruta, "r") as archivo:
        if "spiketimes" not in archivo:
            raise KeyError(
                f"No existe el grupo 'spiketimes' en {ruta.name}"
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
                    f"{ruta.name}, {nombre}: los tiempos no son "
                    "muestras enteras. Revisa sus unidades."
                )

            spikes = np.unique(valores.astype(np.int64))

            if len(spikes) >= MIN_SPIKES:
                if unidad in spikes_por_unidad:
                    raise ValueError(
                        f"Identificador de unidad duplicado: {unidad}"
                    )
                spikes_por_unidad[unidad] = spikes

    return spikes_por_unidad


def calcular_estadisticas(pares):
    resultado = {
        "spearman_rho": np.nan,
        "spearman_p_nominal": np.nan,
        "pearson_r": np.nan,
        "pearson_p_nominal": np.nan,
    }

    if len(pares) < 3:
        return resultado

    if (
        pares["distancia"].nunique() < 2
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


def dibujar_panel(ax, pares, registro, estadisticas):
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
        coeficientes = np.polyfit(
            pares["distancia"],
            pares["sincronia"],
            1,
        )

        x = np.linspace(
            pares["distancia"].min(),
            pares["distancia"].max(),
            200,
        )

        ax.plot(
            x,
            np.polyval(coeficientes, x),
            color="crimson",
            linewidth=2,
            label="Ajuste lineal orientativo",
        )
        ax.legend(fontsize=8)

    rho = estadisticas["spearman_rho"]
    texto_rho = f"{rho:.3f}" if np.isfinite(rho) else "no definido"

    ax.text(
        0.98,
        0.97,
        f"Pares: {len(pares)}\nSpearman ρ: {texto_rho}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
    )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title(f"Registro {registro}")
    ax.set_xlabel(ETIQUETA_DISTANCIA)
    ax.set_ylabel(f"Correlación de actividad — bins de {BIN_MS} ms")
    ax.grid(alpha=0.25)


# ============================================================
# VERIFICACIONES INICIALES
# ============================================================

for ruta in [ARCHIVO_COORDENADAS, *REGISTROS.values()]:
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró: {ruta}")

bin_muestras = int(round(BIN_MS * SAMPLING_RATE / 1000))

if bin_muestras < 1:
    raise ValueError("El tamaño de bin es menor que una muestra.")

duracion_bin_s = bin_muestras / SAMPLING_RATE
coordenadas = cargar_coordenadas(ARCHIVO_COORDENADAS)

print(f"Coordenadas disponibles: {len(coordenadas)} unidades")
print(f"Resultados: {SALIDA}")
print(
    "Se asume que los timestamps HDF5 están en muestras "
    f"y que la frecuencia de muestreo es {SAMPLING_RATE} Hz."
)

resultados = {}
resumen = []


# ============================================================
# ANALIZAR CADA GRABACIÓN POR SEPARADO
# ============================================================

for registro, ruta_hdf5 in REGISTROS.items():
    print("\n" + "=" * 65)
    print(f"REGISTRO {registro}: {ruta_hdf5.name}")
    print("=" * 65)

    spikes_dict = cargar_spikes(ruta_hdf5)

    unidades = sorted(
        set(spikes_dict).intersection(coordenadas.index)
    )

    sin_coordenadas = sorted(
        set(spikes_dict) - set(coordenadas.index)
    )

    print(f"Unidades con ≥ {MIN_SPIKES} spikes: {len(spikes_dict)}")
    print(f"Unidades con coordenadas: {len(unidades)}")

    if sin_coordenadas:
        print(
            f"Advertencia: se omiten {len(sin_coordenadas)} "
            "unidades sin coordenadas."
        )

    if len(unidades) < 2:
        print("No hay suficientes unidades. Se omite el registro.")
        continue

    # Igual que el script original:
    # desde t=0 hasta el último spike de las unidades seleccionadas.
    max_spike = max(spikes_dict[u][-1] for u in unidades)
    n_bins = int(max_spike // bin_muestras + 1)
    duracion_analizada_s = n_bins * duracion_bin_s

    print(f"Duración analizada: {duracion_analizada_s:.3f} s")
    print(f"Número de bins: {n_bins}")

    # Matriz de tasas: filas = unidades, columnas = bins.
    actividad = np.empty(
        (len(unidades), n_bins),
        dtype=np.float64,
    )

    for indice, unidad in enumerate(unidades):
        indices_bin = spikes_dict[unidad] // bin_muestras

        actividad[indice] = np.bincount(
            indices_bin,
            minlength=n_bins,
        ) / duracion_bin_s

    # Descartar unidades sin variabilidad.
    mascara_variable = actividad.std(axis=1) > 0

    unidades = [
        u for u, conservar in zip(unidades, mascara_variable)
        if conservar
    ]
    actividad = actividad[mascara_variable]

    if len(unidades) < 2:
        print("Menos de dos unidades con variabilidad. Se omite.")
        continue

    # Correlación de Pearson entre todas las unidades.
    matriz_correlacion = np.corrcoef(actividad)
    del actividad

    filas = []

    for indice_a, indice_b in combinations(range(len(unidades)), 2):
        unidad_a = unidades[indice_a]
        unidad_b = unidades[indice_b]

        fila_a = coordenadas.loc[unidad_a]
        fila_b = coordenadas.loc[unidad_b]

        if (
            EXCLUIR_MISMO_ELECTRODO
            and fila_a["electrode"] == fila_b["electrode"]
        ):
            continue

        sincronia = matriz_correlacion[indice_a, indice_b]

        if not np.isfinite(sincronia):
            continue

        distancia = np.hypot(
            fila_a["x"] - fila_b["x"],
            fila_a["y"] - fila_b["y"],
        )

        filas.append({
            "registro": registro,
            "unit_a": unidad_a,
            "unit_b": unidad_b,
            "electrode_a": fila_a["electrode"],
            "electrode_b": fila_b["electrode"],
            "x_a": fila_a["x"],
            "y_a": fila_a["y"],
            "x_b": fila_b["x"],
            "y_b": fila_b["y"],
            "distancia": distancia,
            "sincronia": sincronia,
        })

    del matriz_correlacion

    pares = pd.DataFrame(filas)

    if pares.empty:
        print("No hay pares válidos. Se omite el registro.")
        continue

    estadisticas = calcular_estadisticas(pares)

    pares.to_csv(
        SALIDA / f"sincronia_distancia_registro_{registro}.csv",
        index=False,
    )

    resultados[registro] = {
        "pares": pares,
        "estadisticas": estadisticas,
    }

    resumen.append({
        "registro": registro,
        "archivo_hdf5": ruta_hdf5.name,
        "bin_ms": BIN_MS,
        "sampling_rate_hz": SAMPLING_RATE,
        "n_unidades": len(unidades),
        "n_pares": len(pares),
        "duracion_analizada_s": duracion_analizada_s,
        "sincronia_media": pares["sincronia"].mean(),
        "sincronia_mediana": pares["sincronia"].median(),
        **estadisticas,
    })

    print(f"Pares válidos: {len(pares)}")
    print(f"Sincronía media: {pares['sincronia'].mean():.5f}")
    print(f"Spearman ρ: {estadisticas['spearman_rho']:.4f}")
    print(f"Pearson r: {estadisticas['pearson_r']:.4f}")


if not resultados:
    raise ValueError("Ningún registro produjo pares válidos.")


# ============================================================
# GUARDAR TABLAS RESUMEN
# ============================================================

tabla_resumen = pd.DataFrame(resumen)

tabla_resumen.to_csv(
    SALIDA / "resumen_por_registro.csv",
    index=False,
)

todos_pares = pd.concat(
    [contenido["pares"] for contenido in resultados.values()],
    ignore_index=True,
)

todos_pares.to_csv(
    SALIDA / "pares_todos_los_registros.csv",
    index=False,
)

# Comparación descriptiva de los mismos identificadores de par.
# Un par ausente en un registro queda como NaN, no como cero.
comparacion_pares = todos_pares.pivot(
    index=["unit_a", "unit_b"],
    columns="registro",
    values="sincronia",
)

comparacion_pares.columns = [
    f"sincronia_{registro}"
    for registro in comparacion_pares.columns
]

comparacion_pares.reset_index().to_csv(
    SALIDA / "comparacion_mismos_identificadores_de_par.csv",
    index=False,
)


# ============================================================
# LÍMITES COMUNES PARA COMPARAR GRÁFICOS
# ============================================================

x_max = float(todos_pares["distancia"].max())
y_min = min(0.0, float(todos_pares["sincronia"].min()))
y_max = max(0.0, float(todos_pares["sincronia"].max()))
margen_y = max(0.02, 0.05 * (y_max - y_min))

limites_x = (0, x_max * 1.03 if x_max > 0 else 1)
limites_y = (max(-1, y_min - margen_y), min(1, y_max + margen_y))


# ============================================================
# GRÁFICOS INDIVIDUALES
# ============================================================

for registro, contenido in resultados.items():
    fig, ax = plt.subplots(figsize=(9, 6))

    dibujar_panel(
        ax,
        contenido["pares"],
        registro,
        contenido["estadisticas"],
    )

    ax.set_xlim(*limites_x)
    ax.set_ylim(*limites_y)

    fig.tight_layout()
    fig.savefig(
        SALIDA / f"sincronia_distancia_registro_{registro}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# COMPARACIÓN EN PANELES CON LA MISMA ESCALA
# ============================================================

fig, ejes = plt.subplots(
    1,
    len(resultados),
    figsize=(6 * len(resultados), 5),
    sharex=True,
    sharey=True,
    squeeze=False,
)

for ax, (registro, contenido) in zip(
    ejes.ravel(), resultados.items()
):
    dibujar_panel(
        ax,
        contenido["pares"],
        registro,
        contenido["estadisticas"],
    )
    ax.set_xlim(*limites_x)
    ax.set_ylim(*limites_y)

fig.suptitle(
    "Sincronía frente a distancia espacial — comparación de registros"
)
fig.tight_layout()
fig.savefig(
    SALIDA / "comparacion_registros_paneles.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# COMPARACIÓN DESCRIPTIVA DE DISTRIBUCIONES
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

etiquetas = list(resultados)
distribuciones = [
    resultados[r]["pares"]["sincronia"].to_numpy()
    for r in etiquetas
]

cajas = ax.boxplot(
    distribuciones,
    showfliers=False,
    patch_artist=True,
)

ax.set_xticks(
    range(1, len(etiquetas) + 1),
    [f"Registro {r}" for r in etiquetas],
)

for caja, registro in zip(cajas["boxes"], etiquetas):
    caja.set_facecolor(COLORES[registro])
    caja.set_alpha(0.7)

ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_ylabel(f"Correlación de actividad — bins de {BIN_MS} ms")
ax.set_title("Distribución de sincronía por registro")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    SALIDA / "comparacion_distribucion_sincronia.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 65)
print("RESUMEN")
print("=" * 65)

print(
    tabla_resumen[
        [
            "registro",
            "n_unidades",
            "n_pares",
            "duracion_analizada_s",
            "sincronia_media",
            "sincronia_mediana",
            "spearman_rho",
            "pearson_r",
        ]
    ].to_string(index=False)
)

print(
    "\nNota: los valores p son nominales; los pares comparten "
    "unidades y no constituyen observaciones independientes."
)
print(
    "La comparación usa toda la grabación disponible de cada "
    "archivo; no iguala duraciones ni selecciona eventos chirp."
)
print(
    "La tabla de pares coincidentes empareja identificadores. "
    "No demuestra por sí sola que sean las mismas células."
)
print(f"\nAnálisis finalizado. Resultados guardados en:\n{SALIDA}")