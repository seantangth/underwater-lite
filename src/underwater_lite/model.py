"""Inference for the underwater-lite model (ONNX Runtime, CPU by default)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np
from PIL import Image, ImageOps

MODEL_H, MODEL_W = 768, 1024
CLASSES = ("background", "coral", "fish", "elasmobranch", "other")
# RGB colours used for mask previews and overlays (class id = index)
PALETTE = ((0, 0, 0), (255, 99, 71), (255, 215, 0), (0, 160, 255), (154, 205, 50))
# Offsets the EURS Track 2 leaderboard file added to the segmentation logits (off by default here)
LEADERBOARD_CLASS_BIAS = {"fish": 0.5, "elasmobranch": 1.5}
FIT_MODES = ("stretch", "pad")

DEFAULT_MODEL = Path(__file__).resolve().parent / "weights" / "underwater_lite.onnx"

ImageLike = Union[str, os.PathLike, Image.Image, np.ndarray]


@dataclass
class Result:
    """Output for one image, at the input image's own size.

    restored: H x W x 3 uint8 RGB, the restored (colour-corrected, dehazed) image.
    mask: H x W uint8, class id per pixel (see ``CLASSES``).
    water_type_probs: the model's 10-way water-type estimate (types 1 to 10 of the EURS synthetic data).
    logits: 5 x 768 x 1024 float32 segmentation logits in the model's input frame, only if requested.
    """

    restored: np.ndarray
    mask: np.ndarray
    water_type_probs: np.ndarray
    logits: Optional[np.ndarray] = None

    def class_fractions(self) -> Dict[str, float]:
        counts = np.bincount(self.mask.ravel(), minlength=len(CLASSES))
        return {c: float(n) / self.mask.size for c, n in zip(CLASSES, counts)}

    def mask_image(self) -> Image.Image:
        """The mask as a palette PNG-ready image: pixel values are class ids, colours from ``PALETTE``."""
        h, w = self.mask.shape
        im = Image.frombytes("P", (w, h), np.ascontiguousarray(self.mask).tobytes())
        im.putpalette([v for rgb in PALETTE for v in rgb] + [0] * (768 - 3 * len(PALETTE)))
        return im

    def overlay(self, alpha: float = 0.45) -> np.ndarray:
        """Restored image with the non-background classes tinted in their palette colour."""
        colours = np.asarray(PALETTE, dtype=np.float32)[self.mask]
        tint = (self.mask > 0)[..., None] * alpha
        return (self.restored * (1 - tint) + colours * tint).round().astype(np.uint8)


def load_image(image: ImageLike) -> np.ndarray:
    """Read a path, PIL image or array into an H x W x 3 uint8 RGB array (EXIF rotation applied for files)."""
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected an H x W x 3 (RGB) image, got shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def parse_class_bias(spec: Union[None, str, Mapping[str, float]]) -> np.ndarray:
    """``"fish=0.5,elasmobranch=1.5"``, ``"leaderboard"`` or a dict -> per-class logit offsets."""
    bias = np.zeros(len(CLASSES), dtype=np.float32)
    if spec is None or spec == "" or spec == "none":
        return bias
    if isinstance(spec, str):
        if spec == "leaderboard":
            spec = LEADERBOARD_CLASS_BIAS
        else:
            pairs = [p.split("=") for p in spec.split(",") if p.strip()]
            if any(len(p) != 2 for p in pairs):
                raise ValueError(f"class bias must look like 'fish=0.5,elasmobranch=1.5', got {spec!r}")
            spec = {k.strip(): float(v) for k, v in pairs}
    for name, value in spec.items():
        if name not in CLASSES:
            raise ValueError(f"unknown class {name!r}; classes are {', '.join(CLASSES)}")
        bias[CLASSES.index(name)] = float(value)
    return bias


def _to_model_frame(rgb: np.ndarray, fit: str):
    """Resize (and pad) to 768 x 1024. Returns the float input and the box (top, left, h, w) holding the image."""
    h, w = rgb.shape[:2]
    if fit == "stretch":
        box = (0, 0, MODEL_H, MODEL_W)
        if (h, w) == (MODEL_H, MODEL_W):
            frame = rgb
        else:
            frame = np.asarray(Image.fromarray(rgb).resize((MODEL_W, MODEL_H), Image.Resampling.BILINEAR))
    elif fit == "pad":
        s = min(MODEL_H / h, MODEL_W / w)
        nh, nw = max(1, min(MODEL_H, round(h * s))), max(1, min(MODEL_W, round(w * s)))
        small = rgb if (nh, nw) == (h, w) else np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
        top, left = (MODEL_H - nh) // 2, (MODEL_W - nw) // 2
        pads = ((top, MODEL_H - nh - top), (left, MODEL_W - nw - left), (0, 0))
        frame = np.pad(small, pads, mode="symmetric")
        box = (top, left, nh, nw)
    else:
        raise ValueError(f"fit must be one of {FIT_MODES}, got {fit!r}")
    x = frame.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(x), box


class UnderwaterLite:
    """Underwater image restoration + 5-class segmentation in one ~1 M-parameter model.

    Args:
        model_path: ONNX file; defaults to the file shipped with the package.
        providers: ONNX Runtime execution providers; defaults to CPU.
        threads: intra-op threads for ONNX Runtime (None lets it decide).
        fit: how an image is brought to the model's 768 x 1024 input: ``"stretch"`` (resize, like the challenge;
            default) or ``"pad"`` (keep the aspect ratio, mirror-pad the rest).
        sharpen: scale of the model's detail boost; 1.0 is the model as trained and evaluated, 0 switches it off.
        class_bias: per-class logit offsets, e.g. ``{"fish": 0.5}``, ``"fish=0.5"`` or ``"leaderboard"``; none by default.
    """

    def __init__(self, model_path: Optional[Union[str, os.PathLike]] = None, providers: Optional[Sequence[str]] = None,
                 threads: Optional[int] = None, fit: str = "stretch", sharpen: float = 1.0,
                 class_bias: Union[None, str, Mapping[str, float]] = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(str(model_path or DEFAULT_MODEL), sess_options=opts,
                                            providers=list(providers or ["CPUExecutionProvider"]))
        self._outputs = ["restored_base", "detail", "seg_logits", "water_type_probs"]
        names = {o.name for o in self.session.get_outputs()}
        missing = [n for n in self._outputs if n not in names]
        if missing:
            raise ValueError(f"{model_path} is not an underwater-lite model (missing outputs: {missing})")
        if fit not in FIT_MODES:
            raise ValueError(f"fit must be one of {FIT_MODES}, got {fit!r}")
        self.fit, self.sharpen, self.class_bias = fit, float(sharpen), parse_class_bias(class_bias)

    def __call__(self, image: ImageLike, **kwargs) -> Result:
        return self.predict(image, **kwargs)

    def predict(self, image: ImageLike, *, fit: Optional[str] = None, sharpen: Optional[float] = None,
                class_bias: Union[None, str, Mapping[str, float]] = None, return_logits: bool = False) -> Result:
        rgb = load_image(image)
        h, w = rgb.shape[:2]
        x, (top, left, bh, bw) = _to_model_frame(rgb, fit or self.fit)
        base, detail, logits, wt = self.session.run(self._outputs, {"input": x})

        k = self.sharpen if sharpen is None else float(sharpen)
        restored = np.clip(base[0] + k * detail[0], 0.0, 1.0) if k != 0 else base[0]
        bias = self.class_bias if class_bias is None else parse_class_bias(class_bias)
        logits = logits[0] + bias[:, None, None]

        restored = (restored[:, top:top + bh, left:left + bw].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        mask = logits[:, top:top + bh, left:left + bw].argmax(0).astype(np.uint8)
        if (bh, bw) != (h, w):
            restored = np.asarray(Image.fromarray(restored).resize((w, h), Image.Resampling.BICUBIC))
            mask = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
        return Result(restored=restored, mask=mask, water_type_probs=wt[0].astype(np.float32),
                      logits=logits if return_logits else None)
