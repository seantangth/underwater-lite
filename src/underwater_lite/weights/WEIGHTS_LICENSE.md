# Licence of the model weights (`underwater_lite.onnx`)

The **code** in this repository is under the MIT License (`LICENSE`). The **model weights** are not.

`underwater_lite.onnx` is released for **non-commercial research use only**, under the terms of the
**DINOv3 License** (full text: `DINOv3-LICENSE.md` in this folder), for these reasons:

- **DINOv3.** The segmentation student was distilled from a DINOv3 ViT-L/16 teacher (soft labels and a
  feature-distillation loss during training). The DINOv3 weights themselves are not part of this file.
  Whether such a distilled model counts as a "derivative work" under the DINOv3 License is not settled, so these
  weights are distributed under that licence's terms, with a copy of it, as a precaution. Its use restrictions
  (section 1.b.v) apply.
- **USIS16K.** One of the external training sets, USIS16K, is "free for academic research, not for any commercial
  purposes" according to its authors. The weights saw these images during training.
- Other training data and pre-trained parts: the EURS (MaCVi WACV 2027) training and development data; SUIM (MIT),
  UIIS10K, USIS10K and Coralscapes (Apache-2.0); ImageNet-pretrained MobileNetV3-Large from timm (Apache-2.0).

If you need weights without these restrictions, the model has to be retrained without USIS16K and without a DINOv3
teacher. This note is a summary, not legal advice.
