# Organización espacial de la actividad y la sincronía de células ganglionares de retina

Códigos y visor interactivo del análisis exploratorio de registros de retina de ratón obtenidos con una matriz de multielectrodos (MEA) de 16 × 16 posiciones y adquisición a 20 kHz. El trabajo estudia cómo se relacionan la distancia espacial estimada, la ubicación en la matriz y el tipo funcional de las unidades (ON, OFF, ON-OFF) con la actividad y la sincronía durante un protocolo de estimulación *chirp*.

Los resultados son **preliminares y exploratorios**. Las medidas de sincronía y de organización espacial no demuestran por sí solas conexiones sinápticas directas.

## Estructura del repositorio

### `pre_proceso_de_datos/`

| Archivo | Qué hace |
|---|---|
| `impeccion.py` | Imprime la estructura de un HDF5 (grupos, datasets, atributos). |
| `mapa.py` | Mapa de unidades por electrodo a partir del CSV de coordenadas. |
| `mapa_tipo.py` | Calcula el índice de preferencia (PI) por unidad, clasifica en ON, OFF u ON-OFF y genera mapas. Produce `clasificacion_todos_los_registros.csv`. |

### `metricas/`

| Archivo | Qué hace |
|---|---|
| `sincronia_general.py` | Correlación de Pearson de conteos binados (10 ms) frente a distancia, con la grabación completa. |
| `sincronia_evento.py` | Igual que el anterior, separado por evento del estímulo (ON, OFF, FREQ, AMP, adap_0, adap_1, adap_2). |
| `sttc_evento.py` | Spike Time Tiling Coefficient (STTC) por evento frente a distancia, con ventana `DT_MS` configurable. |
| `moran.py` | Tasa de disparo por electrodo, índice de Moran con prueba de permutación y asociación distancia–diferencia de tasa. |
| `tabla_dist.py` | Resume la sincronía promedio por rangos de distancia. |
| `graficos.py` | Gráficos por sexo y tipo (control o transgénico) a partir de `datos_ratones_id.csv`. |

### `visor/`

| Archivo | Qué hace |
|---|---|
| `visor.html` | Visor interactivo en el navegador. Lee un HDF5 (grupo `spiketimes`), el CSV de eventos y el CSV de coordenadas, y recalcula mapas de tasa de disparo con ventana y paso editables. |


## Requisitos

- Python 3.9 o superior.
- Paquetes: `numpy`, `pandas`, `scipy`, `matplotlib`, `h5py`.

```bash
pip install numpy pandas scipy matplotlib h5py
```

- Para el visor: un navegador moderno. El visor descarga la biblioteca `h5wasm` al abrirse, así que la primera carga necesita conexión a internet.

## Datos esperados

Todos los datos **no están incluidos** en este repositorio. Se incluye un ejemplo para el  `visor.html`

- **HDF5 de spikes:** grupo `spiketimes` con un dataset por unidad. Los tiempos deben estar en **muestras enteras** (no en segundos).
- **CSV de eventos:** columnas `start_event`, `end_event`, `subevent_name`, `repetition_name`. Los tiempos están en muestras y comparten origen con el HDF5.
- **CSV de coordenadas:** columnas `Unit`, `electrode`, `x`, `y`.
- **Tabla resumen** (solo para `graficos.py`): `datos_ratones_id.csv`, con una fila por muestra y las columnas `id`, `tipo`, `sexo`, `c2`, `c4`, `c6`, `sttc 2`, `sttc 4`, `sttc 6`, `moran 2`, `moran 4`, `moran 6`. El nombre del archivo se configura en `graficos.py` (variable `ARCHIVO_DATOS`).

### Ubicación de los datos

Cada script busca los archivos a partir de la carpeta donde está guardado el script. La carpeta de cada muestra debe estar **dentro de la carpeta del script**, o bien hay que ajustar la ruta `BASE` en el bloque `CONFIGURACIÓN`.

Estructura esperada de los datos de cada muestra:

Los nombres exactos se editan en cada script. `graficos.py` busca `datos_ratones_id.csv` en su propia carpeta (`metricas/`).

## Uso de los scripts

1. Abre el script y edita el bloque `CONFIGURACIÓN` del inicio: rutas de los HDF5, eventos y coordenadas, frecuencia de muestreo y filtros.
2. Ejecuta cada script desde su carpeta:

```bash
cd pre_proceso_de_datos
python mapa_tipo.py

cd ../metricas
python sincronia_evento.py
python sttc_evento.py
python moran.py
```

Cada script crea su carpeta de resultados con CSV y figuras PNG. Los gráficos se guardan en disco y no abren ventanas.

Orden sugerido:

1. `impeccion.py` y `mapa.py` para revisar la estructura de los archivos y las unidades por electrodo.
2. `mapa_tipo.py` para la clasificación funcional.
3. `sincronia_general.py` y `sincronia_evento.py` para la correlación de actividad.
4. `sttc_evento.py`. Para explorar varias escalas, cambia `DT_MS` (por ejemplo 2, 5 y 10) y ejecuta de nuevo.
5. `moran.py` para la organización espacial.
6. `tabla_dist.py` y `graficos.py` para resúmenes y comparaciones.

## Parámetros por defecto

| Parámetro | Valor | Dónde |
|---|---|---|
| Frecuencia de muestreo | 20 000 Hz | todos los scripts |
| Intervalo de conteo (correlación) | 10 ms | `sincronia_*.py` |
| Ventana del STTC (`DT_MS`) | 10 ms | `sttc_evento.py` |
| Mínimo de spikes totales por unidad | 20 | todos los scripts |
| Mínimo de spikes por unidad y repetición (STTC) | 2 | `sttc_evento.py` |
| Mínimo de repeticiones válidas por par (STTC) | 2 | `sttc_evento.py` |
| Umbral del índice de preferencia (PI) | 0,33 | `mapa_tipo.py` |
| Vecinos para Moran | 4 (relación simetrizada) | `moran.py` |
| Permutaciones | 999 | `moran.py` |
| Semilla | 2026 | `moran.py` |

Los pares de unidades asignadas al mismo electrodo se excluyen. El STTC por par promedia las repeticiones válidas ponderando por su duración.

## Visor interactivo

1. Abre `visor/visor.html` en el navegador (doble clic, o desde el repositorio publicado).
2. En el panel *Archivos originales*, selecciona el HDF5, el CSV de eventos(chirp) y el CSV de coordenadas. Revisa el muestreo y el mínimo de spikes y pulsa **Cargar archivos**.
3. Elige el evento y la repetición (o "Todas: promedio alineado").
4. Ajusta la ventana y el paso (por defecto, 20 ms y 20 ms) y pulsa **Recalcular mapas**.
5. Usa los botones de reproducción, la barra de fotogramas y **Guardar PNG**.

Los archivos se leen localmente en tu equipo: no se suben a ningún servidor.

El visor muestra la **tasa media por unidad en Hz, promediada por electrodo**. No calcula STTC, Pearson ni Moran. Los electrodos sin unidades no se dibujan y no se interpretan como actividad cero. Con ventanas cortas, un solo spike equivale a una tasa alta (con 20 ms, un spike equivale a 50 Hz).

**Límites conocidos:** el HDF5 se copia entero a la memoria del navegador, así que los archivos grandes pueden fallar. Algunas compresiones HDF5 requieren complementos que no están incluidos. 



## Autoría 

Daniela Oviedo
