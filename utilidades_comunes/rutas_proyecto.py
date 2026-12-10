"""Rutas absolutas de las carpetas del proyecto, para no depender del directorio de trabajo."""
from pathlib import Path

DIRECTORIO_RAIZ_PROYECTO = Path(__file__).resolve().parents[1]

DIRECTORIO_CONFIGURACIONES = DIRECTORIO_RAIZ_PROYECTO / "configuraciones"
DIRECTORIO_DATOS = DIRECTORIO_RAIZ_PROYECTO / "datos"
DIRECTORIO_DATOS_CRUDOS = DIRECTORIO_DATOS / "crudos"
DIRECTORIO_DATOS_EXTERNOS = DIRECTORIO_DATOS / "externos"
DIRECTORIO_DATOS_PROCESADOS = DIRECTORIO_DATOS / "procesados"
DIRECTORIO_MODELOS_ENTRENADOS = DIRECTORIO_RAIZ_PROYECTO / "modelos_entrenados"
DIRECTORIO_RESULTADOS = DIRECTORIO_RAIZ_PROYECTO / "resultados"


def asegurar_directorio(ruta_directorio: Path) -> Path:
    """Crea el directorio (y sus padres) si no existe y lo devuelve."""
    ruta_directorio = Path(ruta_directorio)
    ruta_directorio.mkdir(parents=True, exist_ok=True)
    return ruta_directorio
