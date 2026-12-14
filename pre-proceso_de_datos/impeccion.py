import h5py

def inspeccionar_hdf5_completo(archivo_hdf5):
    """Inspecciona todos los datasets y sus atributos"""
    def navegar_y_mostrar(objeto, nombre, profundidad=0):
        indent = "  " * profundidad
        
        # Si es un grupo
        if isinstance(objeto, h5py.Group):
            print(f"{indent}📁 {nombre}/")
            for key in objeto.keys():
                navegar_y_mostrar(objeto[key], key, profundidad + 1)
        
        # Si es un dataset
        elif isinstance(objeto, h5py.Dataset):
            print(f"{indent}📄 {nombre}: shape={objeto.shape}, dtype={objeto.dtype}")
            
            # Muestra atributos si existen
            if len(objeto.attrs) > 0:
                print(f"{indent}   Atributos:")
                for attr_name, attr_value in objeto.attrs.items():
                    print(f"{indent}     - {attr_name}: {attr_value}")
            
            # Busca palabras clave en el nombre
            nombre_lower = nombre.lower()
            if any(k in nombre_lower for k in ['dist', 'pos', 'coord', 'x', 'y', 'z', 'location', 'position']):
                print(f"{indent}   ⚠️ POSIBLE VARIABLE DE POSICIÓN/DISTANCIA")
    
    with h5py.File(archivo_hdf5, 'r') as f:
        print(f"\n{'='*60}")
        print(f"Archivo: {archivo_hdf5}")
        print(f"{'='*60}")
        navegar_y_mostrar(f, '/')

# Ejemplo de uso
archivo = "datos0000.result.curated.raw6.hdf5"
inspeccionar_hdf5_completo(archivo)