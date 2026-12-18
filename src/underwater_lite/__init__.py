"""underwater-lite: underwater image restoration and segmentation with one small ONNX model."""
__version__ = "0.1.0"

from .model import CLASSES, PALETTE, Result, UnderwaterLite, load_image  # noqa: E402

__all__ = ["UnderwaterLite", "Result", "CLASSES", "PALETTE", "load_image", "__version__"]
