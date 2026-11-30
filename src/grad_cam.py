"""Grad-CAM y superposición del mapa de calor (JPS).

Las operaciones de álgebra se hacen con NumPy; TensorFlow y OpenCV son
opcionales y se importan solo cuando se requiere la ruta real.
"""

from __future__ import annotations

import numpy as np

from . import config
from .errors import InvalidImageError, PredictionError
from .preprocess_img import as_array, normalize_to_uint8


def heatmap_from_arrays(conv_output: object, pooled_grads: object) -> np.ndarray:
    """Calcula el mapa de calor a partir de activaciones y gradientes.

    Args:
        conv_output: Arreglo ``(alto, ancho, canales)``.
        pooled_grads: Vector de longitud igual al número de canales.
    """
    activations = as_array(conv_output, "conv_output").astype(np.float32)
    weights = as_array(pooled_grads, "pooled_grads").astype(np.float32).reshape(-1)
    if activations.ndim != 3:
        raise InvalidImageError("conv_output debe tener forma (alto, ancho, canales)")
    if activations.shape[-1] != weights.size:
        raise InvalidImageError(
            "El número de gradientes no coincide con los canales",
            f"grads={weights.size}, canales={activations.shape[-1]}",
        )
    weighted = activations * weights
    heatmap = np.mean(weighted, axis=-1)
    heatmap = np.maximum(heatmap, 0.0)
    peak = float(heatmap.max())
    if peak <= 0.0:
        return np.zeros(heatmap.shape, dtype=np.float32)
    return (heatmap / peak).astype(np.float32)


def demo_heatmap(array: object) -> np.ndarray:
    """Mapa de calor determinista **de demostración**, no clínico."""
    source = normalize_to_uint8(array)
    if source.ndim == 2:
        height, width = source.shape
    else:
        height, width = source.shape[:2]
    rows = np.linspace(-1.0, 1.0, height)[:, None]
    cols = np.linspace(-1.0, 1.0, width)[None, :]
    blob = np.exp(-(rows**2 + cols**2) * 3.0)
    return (blob / float(blob.max())).astype(np.float32)


def _jet_colors(heatmap: np.ndarray) -> np.ndarray:
    """Aproximación JET en NumPy cuando OpenCV no está disponible."""
    values = np.clip(heatmap, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.uint8(np.stack((blue, green, red), axis=-1) * 255.0)


def colorize_heatmap(heatmap: object, *, use_cv2: bool = True) -> np.ndarray:
    """Convierte un mapa ``[0, 1]`` en una imagen BGR de 3 canales."""
    values = as_array(heatmap, "heatmap").astype(np.float32)
    if values.ndim != 2:
        raise InvalidImageError("El mapa de calor debe ser 2D")
    clipped = np.clip(values, 0.0, 1.0)
    if use_cv2:
        try:
            import cv2
        except ImportError:
            return _jet_colors(clipped)
        uint8 = np.uint8(clipped * 255.0)
        return cv2.applyColorMap(uint8, cv2.COLORMAP_JET)
    return _jet_colors(clipped)


def _resize_bilinear(heatmap: np.ndarray, width: int, height: int) -> np.ndarray:
    """Reescala un mapa 2D a ``(alto, ancho)`` con interpolación bilineal suave."""
    from PIL import Image

    values = np.asarray(heatmap, dtype=np.float32)
    if values.ndim != 2:
        raise InvalidImageError("El mapa de calor debe ser 2D")
    if values.shape == (height, width):
        return values
    resized = Image.fromarray(values, mode="F").resize((width, height), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def overlay_heatmap(
    image: object,
    heatmap: object,
    *,
    transparency: float | None = None,
    use_cv2: bool = False,
) -> np.ndarray:
    """Superpone el mapa de calor y devuelve una imagen RGB ``uint8``.

    La opacidad depende de la activación: las zonas que más influyeron se ven
    con color intenso y el resto deja ver la radiografía original.
    """
    source = normalize_to_uint8(image)
    if source.ndim not in (2, 3):
        raise InvalidImageError("La imagen base debe ser 2D o 3D")
    if source.ndim == 2:
        source = np.stack((source, source, source), axis=-1)
    elif source.shape[2] == 1:
        source = np.repeat(source, 3, axis=-1)
    elif source.shape[2] >= 3:
        source = source[:, :, :3]
    alpha = config.heatmap_transparency() if transparency is None else transparency
    if not 0.0 <= alpha <= 1.0:
        raise InvalidImageError("La transparencia debe estar entre 0 y 1")
    smooth = np.clip(_resize_bilinear(as_array(heatmap, "heatmap"), source.shape[1], source.shape[0]), 0.0, 1.0)
    colors_rgb = colorize_heatmap(smooth, use_cv2=use_cv2)[:, :, ::-1].astype(np.float32)
    weight = (smooth * alpha)[:, :, None]
    blended = colors_rgb * weight + source.astype(np.float32) * (1.0 - weight)
    return np.uint8(np.clip(blended, 0, 255))


def compute_real_gradcam(model: object, batch: object, layer_name: str | None = None) -> np.ndarray:
    """Grad-CAM real con ``tf.GradientTape`` (compatible con TF >= 2.16 / Keras 3)."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        from .errors import DependencyMissingError

        raise DependencyMissingError("tensorflow", "Grad-CAM real") from exc
    layer = layer_name or config.conv_layer_name()
    try:
        target_layer = model.get_layer(layer)
        grad_model = tf.keras.models.Model(model.inputs, [target_layer.output, model.outputs[0]])
        tensor = tf.convert_to_tensor(np.asarray(batch, dtype=np.float32))
        with tf.GradientTape() as tape:
            activations, predictions = grad_model(tensor, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            argmax = int(tf.argmax(predictions[0]))
            score = predictions[:, argmax]
        grads = tape.gradient(score, activations)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
        return heatmap_from_arrays(activations[0].numpy(), pooled)
    except PredictionError:
        raise
    except Exception as exc:
        raise PredictionError("No se pudo calcular Grad-CAM", str(exc)) from exc


def generate_heatmap(
    array: object,
    model: object | None = None,
    *,
    batch: object | None = None,
    use_cv2: bool = False,
) -> np.ndarray:
    """Genera y superpone el mapa de calor, con ruta demo claramente separada."""
    if model is not None and getattr(model, "is_demo", False):
        return overlay_heatmap(array, demo_heatmap(array), use_cv2=use_cv2)
    if batch is None:
        from .preprocess_img import preprocess

        batch = preprocess(array, use_cv2=use_cv2)
    heatmap = compute_real_gradcam(model, batch)
    return overlay_heatmap(array, heatmap, use_cv2=use_cv2)
