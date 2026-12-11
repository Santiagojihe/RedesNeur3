"""Módulo 3 (recomendación de destinos). Todo el módulo vive en la carpeta `Modulo 3/`.

Se ejecuta desde esa carpeta:  cd "Modulo 3"  y luego  (desde la carpeta "Modulo 3")  python -m modulo3_recomendacion.<script>
Este archivo agrega la raíz del repositorio al path para poder usar `utilidades_comunes` (configuración y semillas).
"""
import sys
from pathlib import Path

_RAIZ_REPOSITORIO = str(Path(__file__).resolve().parents[2])
if _RAIZ_REPOSITORIO not in sys.path:
    sys.path.insert(0, _RAIZ_REPOSITORIO)
