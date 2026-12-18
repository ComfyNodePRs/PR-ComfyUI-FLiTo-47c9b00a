# Attribution and modifications

The FLiTo inference adapter in this repository is adapted from the [townbox/FLiTo research demo](https://huggingface.co/spaces/townbox/FLiTo/tree/7af155d1e474d52bbbae1f8127beadb8b990d7fa) (upstream revision `7af155d1e474d52bbbae1f8127beadb8b990d7fa`). Its README identifies the implementation as an adaptation of [Apple FLiTo](https://github.com/apple-aiml-research/ml-flito/tree/cbdd9908585873f54b64ce175fd70406ee18fa3c) and links the Apple software license. Apple copyright (C) 2026 and the original license notices are retained.

The implementation runs the pinned, unmodified Apple FLiTo 1-step EMA checkpoint. The adapted inference path uses PyTorch SDPA, a single Euler step, DINOv2 conditioning, length-bucketed window attention, the LiTo voxel/Gaussian decoders and TRELLIS sparse occupancy decoder. This repository adapts the demo's preprocessing and PLY export for ComfyUI inputs, native FILE_3D_PLY output and optional CPU background removal. The example includes ComfyUI's surface extraction and GLB export. No weights are retrained or included.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

- Apple software terms: [licenses/LICENSE](licenses/LICENSE).
- Apple model and model derivative terms: [licenses/LICENSE_MODEL](licenses/LICENSE_MODEL).
- Microsoft TRELLIS source: [licenses/TRELLIS](licenses/TRELLIS). TRELLIS includes MIT-licensed code, and the model card declares MIT.
- DINOv2 checkpoint: [model card](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m), Apache-2.0.
- IS-Net ONNX checkpoint: [model card](https://huggingface.co/jellybox/isnet-general-use), Apache-2.0 as listed by the model publisher.

The sample image was generated procedurally for this repository. It is not a FLiTo training or evaluation dataset image.
