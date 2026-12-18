"""Run the 3D Arena FLiTo 1-step splat pipeline from a ComfyUI image."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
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
        if len(image) != 1:
            raise ValueError("FLiTo expects one image per run.")
        if mask is not None and tuple(mask.shape) != (1, *image.shape[1:3]):
            # Load Image emits a zero 64×64 mask when the file has no alpha.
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
        # FLiTo weights live outside ComfyUI's model registry.
        model_management.free_memory(10 * 1024**3, device)
        model = FLiTo(device)
        try:
            points = model(conditioned, seed)
        finally:
            del model
            model_management.soft_empty_cache()
        if not len(points) or not np.isfinite(points).all():
            raise ValueError("FLiTo produced no valid Gaussian splats.")

        folder, stem, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        path = Path(folder) / f"{stem}_{counter:05}_.ply"
        while path.exists():
            counter += 1
            path = Path(folder) / f"{stem}_{counter:05}_.ply"

        with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as file:
            temp = Path(file.name)
        try:
            write_ply(temp, points)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return {"ui": {"text": [str(path)]}, "result": (str(path), Types.File3D(str(path)))}


NODE_CLASS_MAPPINGS = {"FLiToSaveSplat": FLiToSaveSplat}
NODE_DISPLAY_NAME_MAPPINGS = {"FLiToSaveSplat": "FLiTo 1-Step → Gaussian PLY"}
