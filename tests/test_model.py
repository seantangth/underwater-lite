import numpy as np
import pytest
from PIL import Image

from underwater_lite import CLASSES, UnderwaterLite
from underwater_lite.model import DEFAULT_MODEL, parse_class_bias


@pytest.fixture(scope="module")
def model():
    return UnderwaterLite(threads=2)


def _scene(h, w, seed=0):
    """A bluish-green test picture with a few bright blobs (not a real photo)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    img = np.stack([0.15 + 0.1 * xx, 0.45 + 0.2 * yy, 0.55 + 0.1 * np.sin(6 * xx)], -1)
    for _ in range(5):
        cy, cx, r = rng.random() * h, rng.random() * w, 0.05 * max(h, w)
        blob = np.exp(-(((np.arange(h)[:, None] - cy) ** 2 + (np.arange(w)[None] - cx) ** 2) / (2 * r * r)))
        img += blob[..., None] * rng.random(3) * 0.4
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def test_model_file_shipped():
    assert DEFAULT_MODEL.is_file()
    assert DEFAULT_MODEL.stat().st_size < 10_000_000
    for note in ("WEIGHTS_LICENSE.md", "DINOv3-LICENSE.md"):   # the weights must travel with their licence
        assert (DEFAULT_MODEL.parent / note).is_file()


@pytest.mark.parametrize("fit", ["stretch", "pad"])
@pytest.mark.parametrize("shape", [(768, 1024), (480, 640), (1200, 900), (37, 301)])
def test_output_shapes(model, fit, shape):
    img = _scene(*shape)
    res = model(img, fit=fit)
    assert res.restored.shape == shape + (3,) and res.restored.dtype == np.uint8
    assert res.mask.shape == shape and res.mask.dtype == np.uint8
    assert res.mask.max() < len(CLASSES)
    assert res.water_type_probs.shape == (10,)
    assert abs(float(res.water_type_probs.sum()) - 1.0) < 1e-4


def test_inputs_equivalent(model, tmp_path):
    img = _scene(300, 400)
    path = tmp_path / "x.png"
    Image.fromarray(img).save(path)
    a = model(img)
    for other in (Image.fromarray(img), str(path), path, img.astype(np.float32) / 255.0):
        b = model(other)
        assert np.array_equal(a.mask, b.mask)
        assert np.abs(a.restored.astype(int) - b.restored).max() <= 1


def test_sharpen_scale(model):
    img = _scene(768, 1024)
    off = model(img, sharpen=0.0).restored.astype(int)
    on = model(img, sharpen=1.0).restored.astype(int)
    assert np.abs(on - off).max() > 0          # the detail boost does something
    assert np.array_equal(model(img, sharpen=0.0).mask, model(img).mask)   # and never touches the mask


def test_class_bias(model):
    img = _scene(768, 1024)
    base = model(img, return_logits=True)
    biased = model(img, class_bias="fish=0.5,elasmobranch=1.5", return_logits=True)
    diff = biased.logits - base.logits
    assert np.allclose(diff[2], 0.5) and np.allclose(diff[3], 1.5) and np.allclose(diff[[0, 1, 4]], 0)
    assert np.array_equal(parse_class_bias("leaderboard"), parse_class_bias({"fish": 0.5, "elasmobranch": 1.5}))
    huge = model(img, class_bias={"coral": 1000})
    assert (huge.mask == CLASSES.index("coral")).all()
    with pytest.raises(ValueError):
        parse_class_bias("shark=1")


def test_result_helpers(model):
    res = model(_scene(200, 300))
    fr = res.class_fractions()
    assert set(fr) == set(CLASSES) and abs(sum(fr.values()) - 1) < 1e-6
    m = res.mask_image()
    assert m.mode == "P" and np.array_equal(np.asarray(m), res.mask)
    assert res.overlay().shape == res.restored.shape


def test_bad_input(model):
    with pytest.raises(ValueError):
        model(np.zeros((10, 10, 5), np.uint8))
    with pytest.raises(ValueError):
        model(_scene(50, 50), fit="crop")
