import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

archivo_coordenadas = "datos0006_unit_coordinates.csv"

# Cargar coordenadas
coordenadas = pd.read_csv(archivo_coordenadas)

# Extraer el número de la unidad
coordenadas["unit_number"] = (
    coordenadas["Unit"]
    .str.extract(r"(\d+)")
    .astype(int)
)

# === CONTAR UNIDADES POR ELECTRODO ===
conteo_por_electrodo = coordenadas.groupby("electrode").size().reset_index(name="n_unidades")

# Merge para agregar el conteo a cada fila
coordenadas = coordenadas.merge(conteo_por_electrodo, on="electrode")

# === SEPARAR: electrodos únicos vs múltiples ===
coordenadas_unicos = coordenadas[coordenadas["n_unidades"] == 0].copy()
coordenadas_multiples = coordenadas[coordenadas["n_unidades"] >= 1].copy()

print(f"Electrodos únicos (1 unidad): {coordenadas_unicos['electrode'].nunique()}")
print(f"Electrodos múltiples (>1 unidad): {coordenadas_multiples['electrode'].nunique()}")

# === GRAFICAR ===
plt.figure(figsize=(10, 9))

# 1. Todos los puntos (fondo)
plt.scatter(
    coordenadas["x"],
    coordenadas["y"],
    c=coordenadas["electrode"],
    cmap="viridis",
    s=30,
    alpha=0.6,
    label="Todas las unidades"
)

# 2. Puntos con electrodos múltiples (más grandes y con borde)
plt.scatter(
    coordenadas_multiples["x"],
    coordenadas_multiples["y"],
    c=coordenadas_multiples["electrode"],
    cmap="viridis",
    s=60,
    edgecolors="white",
    linewidth=1,
    alpha=0.9,
    label="Electrodos múltiples"
)

# 3. Agregar etiquetas con CANTIDAD DE NEURONAS (abajo del punto, en negro)
# Solo una etiqueta por electrodo
electrodos_unicos_multiples = coordenadas_multiples.groupby("electrode").first().reset_index()

for idx, row in electrodos_unicos_multiples.iterrows():
    plt.text(
        row["x"],
        row["y"] - 15,  # Desplazar hacia abajo
        str(int(row["n_unidades"])),  # Mostrar número de neuronas
        fontsize=9,
        ha="center",
        va="top",
        color="black",
        weight="bold"
    )

cbar = plt.colorbar(label="Electrodo")
plt.xlabel("X (µm)", fontsize=12)
plt.ylabel("Y (µm)", fontsize=12)
plt.title(f"Neuronas por electrodo", fontsize=13)
plt.grid(True, alpha=0.3)
plt.axis("equal")
plt.tight_layout()
plt.show()

# === Mostrar estadísticas ===
print(f"\nDistribución de neuronas por electrodo:")
print(conteo_por_electrodo["n_unidades"].value_counts().sort_index())

print(f"\nMáximo de neuronas en un electrodo: {conteo_por_electrodo['n_unidades'].max()}")
print(f"Electrodo con más neuronas: {conteo_por_electrodo.loc[conteo_por_electrodo['n_unidades'].idxmax(), 'electrode']}")