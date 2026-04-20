"""
Script para eliminar el fondo de fotos de productos.

Uso:
    python eliminar_fondo.py [--umbral UMBRAL] [--suavizar PIXELS]

Opciones:
    --umbral    Umbral para binarizar la máscara alpha 0-255 (default: 128)
    --suavizar  Píxeles de suavizado en bordes (default: 3)

Usa modelos state-of-the-art (birefnet-general y bria-rmbg) y selecciona
automáticamente el mejor resultado para cada imagen.

Las fotos originales deben estar en la carpeta FOTOS_INICIALES/
Las fotos sin fondo se guardan en FOTOS_SIN_FONDO/ en formato PNG.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from rembg import new_session, remove

# Directorios
DIR_BASE = Path(__file__).parent
DIR_ENTRADA = DIR_BASE / "FOTOS_INICIALES"
DIR_SALIDA = DIR_BASE / "FOTOS_SIN_FONDO"

# Extensiones soportadas
EXTENSIONES = {".jpg", ".jpeg", ".png"}

# Modelos a usar (se prueba ambos y se elige el mejor)
# birefnet-general y bria-rmbg son modelos de 2024, state-of-the-art,
# con calidad comparable a servicios web comerciales (remove.bg, PhotoRoom, etc.)
MODELOS = ["birefnet-general", "bria-rmbg"]


def obtener_imagenes(directorio: Path) -> list[Path]:
    """Retorna lista de archivos de imagen en el directorio."""
    archivos = []
    for archivo in sorted(directorio.iterdir()):
        if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES:
            archivos.append(archivo)
    return archivos


def calcular_calidad_mascara(imagen: Image.Image) -> float:
    """
    Evalúa la calidad de la segmentación.

    Una buena segmentación tiene:
    - Un porcentaje razonable de píxeles opacos (el producto, >20%)
    - Un porcentaje razonable de píxeles transparentes (el fondo, >15%)
    - Pocos píxeles semi-transparentes (bordes limpios)

    Retorna un puntaje donde mayor = mejor segmentación.
    """
    if imagen.mode != "RGBA":
        return 0.0

    alpha = np.array(imagen.split()[3], dtype=np.float32)
    total = alpha.size

    opaco = np.sum(alpha > 200) / total
    transparente = np.sum(alpha < 50) / total
    semi = 1.0 - opaco - transparente

    # Penalizar si el producto es muy pequeño (probablemente se perdió)
    if opaco < 0.10:
        return 0.0

    # Penalizar si casi no hay fondo eliminado
    if transparente < 0.10:
        return 0.0

    # Puntaje: maximizar opaco + transparente, minimizar semi-transparente
    puntaje = (opaco + transparente) - (semi * 2.0)

    return puntaje


def refinar_mascara(imagen: Image.Image, umbral: int = 128, suavizar: int = 3) -> Image.Image:
    """
    Post-procesa la máscara alpha para que sea más definida.

    1. Extrae el canal alpha
    2. Aplica umbral para binarizar (opaco vs transparente)
    3. Suaviza bordes para evitar dientes de sierra
    4. Reaplica la máscara refinada a la imagen
    """
    if imagen.mode != "RGBA":
        return imagen

    r, g, b, alpha = imagen.split()

    # Convertir alpha a numpy para procesamiento
    alpha_np = np.array(alpha, dtype=np.float32)

    # Binarizar con umbral: todo lo que esté por encima del umbral es opaco
    alpha_binaria = np.where(alpha_np > umbral, 255.0, 0.0).astype(np.uint8)

    # Crear imagen de la máscara binarizada
    mascara_refinada = Image.fromarray(alpha_binaria, mode="L")

    # Suavizar bordes para evitar efecto dentado (feathering)
    if suavizar > 0:
        mascara_refinada = mascara_refinada.filter(
            ImageFilter.GaussianBlur(radius=suavizar)
        )

    # Recomponer imagen con la máscara refinada
    resultado = Image.merge("RGBA", (r, g, b, mascara_refinada))
    return resultado


def procesar_imagen(
    ruta_entrada: Path,
    ruta_salida: Path,
    sesiones: dict,
    umbral: int = 128,
    suavizar: int = 3,
) -> str:
    """
    Elimina el fondo probando múltiples modelos y eligiendo el mejor.
    Retorna el nombre del modelo ganador.
    """
    with Image.open(ruta_entrada) as img:
        mejor_resultado = None
        mejor_puntaje = -1.0
        mejor_modelo = ""

        for nombre_modelo, session in sesiones.items():
            resultado = remove(img, session=session)
            puntaje = calcular_calidad_mascara(resultado)

            if puntaje > mejor_puntaje:
                mejor_puntaje = puntaje
                mejor_resultado = resultado
                mejor_modelo = nombre_modelo

        # Refinar la máscara del mejor resultado
        mejor_resultado = refinar_mascara(mejor_resultado, umbral=umbral, suavizar=suavizar)
        mejor_resultado.save(ruta_salida, format="PNG")

        return mejor_modelo


def main():
    parser = argparse.ArgumentParser(description="Eliminar fondo de fotos de productos")
    parser.add_argument(
        "--umbral",
        type=int,
        default=128,
        help="Umbral para binarizar máscara alpha 0-255 (default: 128)",
    )
    parser.add_argument(
        "--suavizar",
        type=int,
        default=1,
        help="Píxeles de suavizado en bordes (default: 1)",
    )
    args = parser.parse_args()

    # Verificar que exista el directorio de entrada
    if not DIR_ENTRADA.exists():
        DIR_ENTRADA.mkdir(parents=True)
        print(f"Se creó la carpeta '{DIR_ENTRADA.name}/'.")
        print("Coloca tus fotos ahí y vuelve a ejecutar el script.")
        sys.exit(0)

    # Crear directorio de salida si no existe
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)

    # Obtener imágenes
    imagenes = obtener_imagenes(DIR_ENTRADA)

    if not imagenes:
        print(f"No se encontraron imágenes en '{DIR_ENTRADA.name}/'.")
        print(f"Formatos soportados: {', '.join(sorted(EXTENSIONES))}")
        sys.exit(0)

    print(f"Configuración:")
    print(f"  Modelos:   {', '.join(MODELOS)} (selección automática)")
    print(f"  Umbral:    {args.umbral}")
    print(f"  Suavizado: {args.suavizar}px")
    print(f"\nSe encontraron {len(imagenes)} imagen(es) para procesar.\n")

    # Cargar ambos modelos
    sesiones = {}
    for modelo in MODELOS:
        print(f"Cargando modelo '{modelo}'...")
        sesiones[modelo] = new_session(modelo)
    print("Modelos cargados.\n")

    procesadas = 0
    errores = 0
    inicio_total = time.time()

    for i, imagen in enumerate(imagenes, 1):
        nombre_salida = imagen.stem + ".png"
        ruta_salida = DIR_SALIDA / nombre_salida

        print(f"[{i}/{len(imagenes)}] Procesando: {imagen.name} ... ", end="", flush=True)

        try:
            inicio = time.time()
            modelo_usado = procesar_imagen(
                imagen,
                ruta_salida,
                sesiones=sesiones,
                umbral=args.umbral,
                suavizar=args.suavizar,
            )
            duracion = time.time() - inicio
            print(f"OK ({duracion:.1f}s) [modelo: {modelo_usado}]")
            procesadas += 1
        except Exception as e:
            print(f"ERROR: {e}")
            errores += 1

    # Resumen
    tiempo_total = time.time() - inicio_total
    print(f"\n{'='*50}")
    print(f"Resumen:")
    print(f"  Procesadas correctamente: {procesadas}")
    if errores:
        print(f"  Errores: {errores}")
    print(f"  Tiempo total: {tiempo_total:.1f}s")
    print(f"  Fotos sin fondo en: {DIR_SALIDA.name}/")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
