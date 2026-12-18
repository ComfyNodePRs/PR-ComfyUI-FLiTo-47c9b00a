# Inference implementation adapted from the townbox/FLiTo research demo.
# See NOTICE.md and licenses/ for attribution and upstream license terms.
"""Image checks, optional CPU background removal and FLiTo conditioning crop."""

from functools import lru_cache

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps


@lru_cache(maxsize=1)
def segmenter():
    import onnxruntime as ort

    path = hf_hub_download(
        "jellybox/isnet-general-use",
        "isnet-general-use_1024.onnx",
        revision="bc3706ce4ee38a3db2c3c58082a92582fcdfcfdc",
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def foreground(image):
    model = segmenter()
    rgb = image.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    batch = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None] / 255 - 0.5
    mask = model.run(None, {model.get_inputs()[0].name: batch})[0][0, 0]
    if np.ptp(mask) < 1e-4:
        raise ValueError("No foreground found. Try disabling background removal.")
    mask = (mask - mask.min()) * (255 / np.ptp(mask))
    return Image.fromarray(mask.astype(np.uint8)).resize(image.size, Image.Resampling.LANCZOS)


def prepare_rgba(image, remove_background):
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    alpha = image.getchannel("A")
    if remove_background and alpha.getextrema()[0] == 255:
        alpha = foreground(image)
        image.putalpha(alpha)
    bbox = alpha.point(lambda a: 255 if a > 204 else 0).getbbox()
    if not bbox:
        raise ValueError("No opaque object found. Choose another image or disable background removal.")
    # Leave about 10% margin on each side and preserve straight alpha.
    square = ImageOps.pad(image.crop(bbox), (414, 414), method=Image.Resampling.LANCZOS)
    return np.array(ImageOps.expand(square, 52))
