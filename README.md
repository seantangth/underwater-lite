# underwater-lite

Restore underwater photos and segment what is in them, on a CPU, with one small model.

- **Restoration:** removes the blue-green cast and haze of underwater images.
- **Segmentation:** labels every pixel as `background`, `coral`, `fish`, `elasmobranch` (sharks and rays) or `other`.
- **Small:** one ONNX file, 0.99 M parameters, 4 MB. Under a second per photo on a 4-core CPU (0.7 s for a 12 MP image in our test); no GPU or PyTorch needed.

The model is our Track 2 entry to the EURS challenge (Embedded Underwater Restoration and Segmentation) at
MaCVi, WACV 2027, built to run on a Jetson AGX Orin. This package wraps it for everyday use: any image size, a
command line tool and a Python API.

## Install

```bash
pip install underwater-lite
# or the latest code from GitHub:
pip install git+https://github.com/seantangth/underwater-lite
```

Python 3.10 or newer. Dependencies: `numpy`, `onnxruntime`, `pillow`. The model file ships with the package.

## Command line

```bash
underwater-lite photos/ results/            # every image in photos/
underwater-lite dive.jpg results/ --overlay # one image, plus a tinted preview
```

For each image `x.jpg` it writes:

| File | Content |
|---|---|
| `x_restored.png` | restored image, same size as the input |
| `x_mask.png` | palette PNG; pixel value = class id (0 background, 1 coral, 2 fish, 3 elasmobranch, 4 other) |
| `x_overlay.jpg` | restored image with the classes tinted (only with `--overlay`) |

Options:

| Option | Default | Meaning |
|---|---|---|
| `--fit stretch\|pad` | `stretch` | `stretch` resizes to the model's 1024×768 input, as in the challenge. `pad` keeps the aspect ratio and mirror-pads the rest; try it for portrait or very wide photos. |
| `--sharpen S` | `1` | scale of the model's detail boost; `0` switches it off |
| `--class-bias SPEC` | none | add offsets to class scores, e.g. `fish=0.5` to find more fish; `leaderboard` gives the offsets of our challenge submission |
| `--recursive` | off | also process sub-folders |
| `--no-restored`, `--no-mask` | | skip one of the outputs |
| `--threads N` | auto | CPU threads |

## Python

```python
from underwater_lite import UnderwaterLite

model = UnderwaterLite()                 # CPU; pass providers=[...] for other ONNX Runtime backends
res = model("dive.jpg")                  # also takes a PIL image or an H x W x 3 uint8 / float array

res.restored            # H x W x 3 uint8 RGB
res.mask                # H x W uint8 class ids, see underwater_lite.CLASSES
res.class_fractions()   # share of pixels per class, e.g. {'background': ..., 'coral': ..., ...}
res.water_type_probs    # the model's 10-way water-type estimate
res.overlay()           # preview array
res.mask_image().save("mask.png")

res = model("dive.jpg", fit="pad", sharpen=0.5, class_bias={"fish": 0.5}, return_logits=True)
```

## How it works

One network with two branches, trained for the EURS challenge:

- A MobileNetV3-Large encoder with a light FPN decoder for segmentation, **distilled from a DINOv3 ViT-L/16
  teacher** (soft labels plus feature distillation) and trained on the EURS data and public underwater datasets.
- A separate restoration encoder that predicts the water type and per-pixel transmission, backscatter and colour
  corrections (a physics-guided image-formation model), plus a small detail boost whose strength depends on the
  predicted water type.

The full method, training data and the exact challenge file are in
[EURS-MaCVi2027-APC_TDC-track2](https://github.com/seantangth/EURS-MaCVi2027-APC_TDC-track2).

### Differences from the challenge submission

`underwater_lite.onnx` is made from the leaderboard file by `tools/make_onnx.py` (graph edits only, same learned
weights):

1. **Class-score offsets removed.** The submission added +0.5 to fish and +1.5 to elasmobranch scores; those values
   were kept after comparing leaderboard scores, so they are off by default here. `class_bias="leaderboard"` puts them
   back and then gives the same segmentation scores as the submission (checked to within 2e-6).
2. **Portrait override removed.** The submission switched to a fixed strong sharpening when an input looked like a
   portrait photo stretched to landscape, to suit how the challenge scored such images. Here the sharpening always
   follows the predicted water type. For landscape-like images the restored output matches the submission to within
   about 1e-4; for portrait-like images it is less sharp.
3. **Extra outputs** for the restored image before the detail boost, the boost itself and the water-type estimate, so
   `sharpen` can scale the boost.

## Limits

- The model works at 1024×768 internally. Larger photos are restored at that size and scaled back up, so fine detail
  is softer than in the original; the mask is upscaled with nearest-neighbour.
- It was trained on the EURS data (synthetic water degradations of real underwater scenes) and a few public datasets.
  Results on very different footage (deep-sea lighting, strong artificial light, murky harbours) are untested.
- In a quick check on 13 real photos that were not in the training data, it worked best in clear tropical water:
  fish, a stingray, a turtle and reef were labelled correctly. Two weak spots showed up:
  - **Murky green water:** rocks are often labelled `coral`, and small animals such as starfish and scallops can be
    labelled `fish`.
  - **Photos without a strong water cast:** the colour correction assumes there is a cast to remove, so a neutral or
    warm photo (for example sand in shallow water) can come out with a blue tint. Use the mask and keep your original
    image, or skip the restored output, for such photos.
- Five classes only; anything that is not coral, fish or elasmobranch is either `other` or background. In the check
  above a turtle was labelled `other`, while divers and a wreck stayed background.
- `stretch` distorts the aspect ratio of non-4:3 images on the way in (outputs are resized back); `pad` avoids that
  but gives the model fewer pixels of the image.

## Licence

- **Code:** MIT (`LICENSE`).
- **Model weights:** non-commercial research use only, under the DINOv3 License terms. See
  [`WEIGHTS_LICENSE.md`](https://github.com/seantangth/underwater-lite/blob/main/src/underwater_lite/weights/WEIGHTS_LICENSE.md) for why (DINOv3 teacher; the USIS16K training
  set is academic, non-commercial only) and [`DINOv3-LICENSE.md`](https://github.com/seantangth/underwater-lite/blob/main/src/underwater_lite/weights/DINOv3-LICENSE.md) for
  the licence text.

## Citation

If you use this package, please cite it (see `CITATION.cff`) and the EURS challenge at MaCVi, WACV 2027.

## Development

```bash
pip install -e ".[test]"
pytest
python tools/make_onnx.py submitted_model.onnx src/underwater_lite/weights/underwater_lite.onnx   # needs: pip install onnx
```

`space/` holds the browser demo page (a static Hugging Face Space that runs the same ONNX file with onnxruntime-web).
To release to PyPI, set the version in `pyproject.toml`, `src/underwater_lite/__init__.py` and `CITATION.cff`, then
publish a GitHub release whose tag is `v` plus that version; `.github/workflows/release.yml` builds, tests and uploads it.
