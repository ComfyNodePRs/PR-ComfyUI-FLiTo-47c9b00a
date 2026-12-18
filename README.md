# ComfyUI-FLiTo

**Fast one-step image-to-3D with splat-to-mesh conversion in ComfyUI.** [Apple FLiTo](https://github.com/apple-aiml-research/ml-flito) generated this mask's Gaussian splat in **6.3 s** on an RTX 4080 Laptop GPU. The included workflow converts the splat to a colored polygon mesh and exports **GLB in 10.8 s total**. Both outputs have interactive 3D previews. [Benchmark details](#laptop-demo)

![Mask input, FLiTo Gaussian splat and ComfyUI polygon mesh](examples/comparison.jpg)

**Research use only.** The original FLiTo model is subject to the [Apple Machine Learning Research Model License Agreement](licenses/LICENSE_MODEL). It permits non-commercial scientific research and academic development. See [licensing and attribution](#licensing-and-attribution).

## Laptop demo

[![FLiTo running in the English ComfyUI interface on an RTX 4080 Laptop GPU](examples/laptop-demo.jpg)](https://github.com/DenisKochetov/ComfyUI-FLiTo/raw/refs/heads/main/examples/laptop-demo.mp4)

[Watch the ComfyUI screen recording](https://github.com/DenisKochetov/ComfyUI-FLiTo/raw/refs/heads/main/examples/laptop-demo.mp4)

The recording shows the image upload, queue execution, both 3D previews and an orbit in the mesh viewer. The recorded run took 19.0 s. The generation is shown in real time and only the final orbit is sped up.

The 6.3 s splat and 10.8 s full workflow times are medians of separate repeat runs on an RTX 4080 Laptop GPU (12 GB) with Windows, ComfyUI 0.49.0 and PyTorch 2.14.1+cu130. Checkpoints were cached on disk and FLiTo inference ran each time. The first splat run after server restart took 13.5 s. The mesh used a 256 grid and level 0.15.

## What's included

- One-step FLiTo inference with the original EMA checkpoint and LiTo Gaussian and voxel decoders.
- PyTorch SDPA inference and windowed attention with no custom CUDA extensions to build.
- Optional CPU IS-Net background removal. Existing input alpha has priority.
- Binary Gaussian PLY with degree-three spherical harmonics and a native ComfyUI 3D-file output.
- An example workflow with interactive splat preview, native mesh extraction at `level=0.15`, and GLB save/preview.

The mesh workflow reconstructs a surface from the Gaussian splat using ComfyUI's built-in meshing nodes. Apple's optional SDF and PBR mesh decoders are not integrated in this release.

## Installation

Requirements: NVIDIA CUDA GPU with BF16 support, a CUDA-enabled PyTorch installation, and ComfyUI **0.49.0** (the example workflow uses its native splat/mesh nodes).

Run from the ComfyUI directory in its Python environment:

```bash
git clone https://github.com/DenisKochetov/ComfyUI-FLiTo.git custom_nodes/ComfyUI-FLiTo
python -m pip install -r custom_nodes/ComfyUI-FLiTo/requirements.txt
```

For Windows portable ComfyUI, run from the portable installation root:

```powershell
git clone https://github.com/DenisKochetov/ComfyUI-FLiTo.git ComfyUI/custom_nodes/ComfyUI-FLiTo
.\python_embeded\python.exe -m pip install -r ComfyUI/custom_nodes/ComfyUI-FLiTo/requirements.txt
```

The only explicit additional Python dependencies are `huggingface-hub` and `onnxruntime`. ComfyUI already supplies PyTorch, NumPy, Pillow and safetensors, and its transformers dependency generally supplies Hugging Face Hub. ONNX Runtime is needed for optional background removal.

Restart ComfyUI. The node will be available as **FLiTo 1-Step → Gaussian PLY** under `3d/FLiTo`.

### Model downloads

The node automatically downloads pinned original model files to the Hugging Face Hub cache. No checkpoints are shipped here. The initial model download is approximately 5.6 GB, including the optional background remover.

| Component | Source | File | License |
| --- | --- | --- | --- |
| FLiTo generator and LiTo decoders | [apple/FLiTo](https://huggingface.co/apple/FLiTo) | `flito_1step.ckpt` | Apple AMLR |
| DINOv2 | [timm/vit_large_patch14_reg4_dinov2.lvd142m](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m) | `model.safetensors` | Apache-2.0 |
| Sparse structure decoder | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) | `ckpts/ss_dec_conv3d_16l8_fp16.safetensors` | MIT |
| Background remover (optional) | [jellybox/isnet-general-use](https://huggingface.co/jellybox/isnet-general-use) | `isnet-general-use_1024.onnx` | Apache-2.0 |

Set `HF_HUB_CACHE` before starting ComfyUI to reuse an existing cache or put the models on another drive, for example:

```powershell
$env:HF_HUB_CACHE = 'E:/models/huggingface-hub'
```

```bash
export HF_HUB_CACHE=/path/to/huggingface-hub
```

## Example workflow

1. Copy [flito-example.png](examples/flito-example.png) to ComfyUI's `input` directory, or choose your own object image in Load Image.
2. Load [FLiTo 1-Step.json](workflows/FLiTo%201-Step.json) in ComfyUI.
3. Queue the workflow.

The native Preview Splat node displays the Gaussian reconstruction. The mesh branch connects Get Splat → Extract Mesh from Splat → Create 3D File (from Mesh) → Save 3D (Advanced). Saved files are under `ComfyUI/output/FLiTo/`.

For mesh extraction, `level=0.15` is the starting point validated on the tested FLiTo objects. Larger isosurface levels can discard thin or low-density surfaces. Lower levels can thicken geometry. Change the resolution and level to suit the object. The viewer's up direction is configured for the FLiTo frame.

The mesh is vertex-colored. It does not provide UV textures or PBR materials.

## Tested environments

| Platform | ComfyUI | Python | PyTorch | GPU | Status |
| --- | --- | --- | --- | --- | --- |
| Windows | 0.49.0 | 3.13.2 | 2.14.1+cu130 | RTX 4080 Laptop (12 GB) | PNG alpha + JPEG background removal, splat preview, mesh preview, GLB export passed |
| Linux | 0.49.0 | 3.11.16 | 2.9.1+cu128 | NVIDIA A40 (46 GiB) | PNG alpha + JPEG background removal, PLY, GLB and preview delivery verified via API |

The Windows integration was independently tested through the ComfyUI API with alpha PNG, JPEG background removal and the bundled procedural example. The full graph took 6–7 seconds on the first two images and 16 seconds on the bundled example, with cached weights. FLiTo inference alone used about 5.7 GiB of reserved GPU memory in an earlier test. Mesh memory and time depend on resolution and input.

## Licensing and attribution

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

- Apple FLiTo source code is distributed under the [Apple software license](LICENSE).
- FLiTo model and model derivatives are governed by the [Apple Machine Learning Research Model License Agreement](licenses/LICENSE_MODEL).
- The PyTorch inference adaptation is based on the [townbox/FLiTo research demo](https://huggingface.co/spaces/townbox/FLiTo), which adapts Apple's and Microsoft's implementations. The integration adds ComfyUI image/mask inputs, local PLY export and native 3D-file output. See [NOTICE.md](NOTICE.md) for source revisions and third-party notices.

This is an independent community integration. The Apple model license covers non-commercial research only, including any model derivatives.
