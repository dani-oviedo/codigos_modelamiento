import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. CARGAR RESULTADOS
# ============================================================

archivo_csv = "sincronia_vs_distancia.csv"

pares = pd.read_csv(archivo_csv)

print("Columnas disponibles:")
print(pares.columns.tolist())

print("\nNúmero total de pares:")
print(len(pares))

# Conservar solo valores numéricos válidos
pares = pares.dropna(subset=["distancia", "sincronia"]).copy()

# ============================================================
# 2. DEFINIR RANGOS DE DISTANCIA
# ============================================================

# Rangos ajustables según la escala de tus coordenadas.
bins = [0, 100, 200, 400, 600, 800, 1000, 1200, 1600, np.inf]

labels = [
    "0–100",
    "100–200",
    "200–400",
    "400–600",
    "600–800",
    "800–1000",
    "1000–1200",
    "1200–1600",
    ">1600"
]

pares["rango_distancia"] = pd.cut(
    pares["distancia"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=True
)

# ============================================================
# 3. CALCULAR SINCRONÍA PROMEDIO POR GRUPO
# ============================================================

resumen = (
    pares
    .groupby("rango_distancia", observed=False)
    .agg(
        n_pares=("sincronia", "count"),
        distancia_promedio=("distancia", "mean"),
        sincronia_promedio=("sincronia", "mean"),
        sincronia_mediana=("sincronia", "median"),
        desviacion=("sincronia", "std")
    )
    .reset_index()
)

# Error estándar: permite ver incertidumbre aproximada de la media.
resumen["error_estandar"] = (
    resumen["desviacion"] / np.sqrt(resumen["n_pares"])
)

# Eliminar grupos vacíos, si los hubiera.
resumen = resumen.dropna(subset=["sincronia_promedio"]).copy()

print("\nResumen de sincronía por distancia:")
print(resumen)

# Guardar el resumen como nuevo CSV.
resumen.to_csv("resumen_sincronia_por_distancia.csv", index=False)

# ============================================================
# 4. GRAFICAR PROMEDIO DE SINCRONÍA POR DISTANCIA
# ============================================================

plt.figure(figsize=(11, 6))

plt.errorbar(
    resumen["rango_distancia"].astype(str),
    resumen["sincronia_promedio"],
    yerr=resumen["error_estandar"],
    fmt="o-",
    color="steelblue",
    ecolor="black",
    capsize=4,
    linewidth=2,
    markersize=7,
    label="Sincronía promedio ± error estándar"
)

plt.axhline(
    y=0,
    color="gray",
    linestyle="--",
    linewidth=1
)

plt.xlabel("Rango de distancia espacial", fontsize=12)
plt.ylabel("Sincronía promedio", fontsize=12)
plt.title(
    "Sincronía promedio entre pares de neuronas según distancia espacial",
    fontsize=13
)

plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

# Guardar imagen ANTES de mostrarla.
plt.savefig(
    "sincronia_promedio_por_distancia.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nImagen guardada: sincronia_promedio_por_distancia.png")
print("Tabla guardada: resumen_sincronia_por_distancia.csv")