"""UAO-Neumonia: detección de neumonía con pipeline auditable (JPS).

El paquete no importa GUI, TensorFlow ni librerías nativas al cargarse.
"""

from __future__ import annotations

from .errors import NeumoniaError
from .service import Prediction, analyze, format_prediction

__version__ = "2.0.0-jps"
__all__ = ["NeumoniaError", "Prediction", "__version__", "analyze", "format_prediction"]
