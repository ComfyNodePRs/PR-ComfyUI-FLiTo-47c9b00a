"""Run the 3D Arena FLiTo 1-step splat pipeline from a ComfyUI image."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image

import folder_paths
from comfy import model_management
from comfy_api.latest import Types

from .flito import FLiTo
from .formats import write_ply
from .prepare import prepare_rgba


class FLiToSaveSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**64 - 1}),
                "filename_prefix": ("STRING", {"default": "FLiTo/splat"}),
                "remove_background": ("BOOLEAN", {"default": True}),
            },
            "optional": {"mask": ("MASK",)},
        }

    RETURN_TYPES = ("STRING", "FILE_3D_PLY")
    RETURN_NAMES = ("ply_path", "model_3d")
    FUNCTION = "generate"
    CATEGORY = "3d/FLiTo"
    OUTPUT_NODE = True

    def generate(self, image, seed, filename_prefix, remove_background, mask=None):
        points = reconstruct(image, mask, remove_background, seed)
        path = save_file(filename_prefix, ".ply", lambda temp: write_ply(temp, points))
        return {"ui": {"text": [str(path)]}, "result": (str(path), Types.File3D(str(path)))}


class FLiToSaveSDFMesh(FLiToSaveSplat):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema["required"]["filename_prefix"] = ("STRING", {"default": "FLiTo/apple-sdf"})
        return schema

    RETURN_TYPES = ("STRING", "FILE_3D_PLY", "STRING", "FILE_3D_GLB")
    RETURN_NAMES = ("ply_path", "splat", "glb_path", "mesh")

    def generate(self, image, seed, filename_prefix, remove_background, mask=None):
        from .sdf import decode_sdf

        points, latent, xyz = reconstruct(image, mask, remove_background, seed, sdf=True)
        try:
            glb = decode_sdf(points, latent, xyz)
        finally:
            del latent, xyz
            model_management.soft_empty_cache()
        ply_path = save_file(filename_prefix, ".ply", lambda temp: write_ply(temp, points))
        glb_path = save_file(filename_prefix, ".glb", lambda temp: temp.write_bytes(glb))
        return {
            "ui": {"text": [str(ply_path), str(glb_path)]},
            "result": (str(ply_path), Types.File3D(str(ply_path)), str(glb_path), Types.File3D(str(glb_path))),
        }


def reconstruct(image, mask, remove_background, seed, *, sdf=False):
    if len(image) != 1:
        raise ValueError("FLiTo expects one image per run.")
    if mask is not None and tuple(mask.shape) != (1, *image.shape[1:3]):
        # Load Image emits a zero 64x64 mask when the file has no alpha.
        if tuple(mask.shape) != (1, 64, 64) or mask.count_nonzero().item():
            raise ValueError("Connect one mask with the same dimensions as the image.")
        mask = None

    rgb = (image[0].detach().cpu().clamp(0, 1) * 255).round().byte().numpy()
    rgba = Image.fromarray(rgb).convert("RGBA")
    if mask is not None:
        alpha = ((1 - mask[0].detach().cpu().clamp(0, 1)) * 255).round().byte().numpy()
        rgba.putalpha(Image.fromarray(alpha))
    conditioned = prepare_rgba(rgba, remove_background)
    device = model_management.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("This FLiTo node requires an NVIDIA CUDA device.")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("FLiTo requires a CUDA GPU with BF16 support.")
    # FLiTo weights live outside ComfyUI's model registry.
    model_management.free_memory(10 * 1024**3, device)
    model = FLiTo(device)
    try:
        result = model.generate(conditioned, seed, sdf=sdf)
    finally:
        del model
        model_management.soft_empty_cache()
    points = result[0] if sdf else result
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("FLiTo produced no valid Gaussian splats.")
    return result


def save_file(filename_prefix, extension, write):
    folder, stem, counter, _, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory()
    )
    path = Path(folder) / f"{stem}_{counter:05}_{extension}"
    while path.exists():
        counter += 1
        path = Path(folder) / f"{stem}_{counter:05}_{extension}"
    with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as file:
        temp = Path(file.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


NODE_CLASS_MAPPINGS = {"FLiToSaveSplat": FLiToSaveSplat, "FLiToSaveSDFMesh": FLiToSaveSDFMesh}
NODE_DISPLAY_NAME_MAPPINGS = {"FLiToSaveSDFMesh": "FLiTo 1-Step (Apple SDF Mesh)", "FLiToSaveSplat": "FLiTo 1-Step → Gaussian PLY"}
