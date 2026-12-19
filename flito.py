# Inference implementation adapted from the townbox/FLiTo research demo.
# See NOTICE.md and licenses/ for attribution and upstream license terms.
"""Single-image FLiTo 1-step inference with PyTorch SDPA.

Adapted from apple-aiml-research/ml-flito (Copyright 2026 Apple Inc.,
see licenses/LICENSE) and Microsoft's TRELLIS (see licenses/TRELLIS).
This is a fixed-architecture inference path for the pinned checkpoint only.
"""

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


class Weights:
    """A view into the original state dict, with no module initialization or copies."""

    def __init__(self, state, prefix=""):
        self.state = state
        self.prefix = prefix

    def sub(self, name):
        return Weights(self.state, self.prefix + name + ".")

    def __getitem__(self, name):
        return self.state[self.prefix + name]

    def linear(self, name, x):
        return F.linear(x, self[name + ".weight"], self.state.get(self.prefix + name + ".bias"))

    def norm(self, name, x, eps=1e-6):
        return F.layer_norm(x.float(), x.shape[-1:], self[name + ".weight"], self[name + ".bias"], eps)

    def rms(self, name, x, eps=1e-6):
        return F.rms_norm(x.float(), x.shape[-1:], self[name + ".scale"], eps)

    def mlp(self, x, *, gelu="tanh"):
        return self.linear("fc2", F.gelu(self.linear("fc1", x), approximate=gelu))

    def swiglu(self, x):
        a, b = self.linear("w12", x).chunk(2, dim=-1)
        return self.linear("w3", F.silu(a) * b)


def attend(q, k, v, heads, mask=None):
    """Attention for a batch of sequences in (batch, tokens, channels) order."""
    q, k, v = (t.to(v.dtype).unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return x.transpose(1, 2).flatten(2)


def image_tokens(dino, patch, rgba):
    # DINOv2 ViT-L/14 with four register tokens at its native 37 x 37 grid.
    rgb, alpha = rgba.split([3, 1], dim=1)
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb = (rgb * alpha - mean) / std

    def embed(w, x):
        return F.conv2d(x, w["weight"], w["bias"], stride=14).flatten(2).transpose(1, 2)

    patches = embed(dino.sub("patch_embed.proj"), rgb) + dino["pos_embed"]
    x = torch.cat((dino["cls_token"], dino["reg_token"], patches), dim=1)
    features = []
    for i in range(24):
        b = dino.sub(f"blocks.{i}")
        qkv = b.linear("attn.qkv", b.norm("norm1", x)).chunk(3, -1)
        x = x + b["ls1.gamma"] * b.linear("attn.proj", attend(*qkv, heads=16))
        x = x + b["ls2.gamma"] * b.sub("mlp").mlp(b.norm("norm2", x), gelu="none")
        if i in (4, 11, 17, 23):
            features.append(x)
    features = F.layer_norm(torch.cat(features, -1), (4096,))
    extra = embed(patch.sub("learnable_model"), torch.cat((rgb, alpha), 1))
    extra = torch.cat((patch["learnable_paddings"][None], extra), dim=1)
    return torch.cat((features, extra), dim=-1)


def voxel_windows(xyz, shift):
    """Group occupied cells into shifted windows, bucketing similar lengths.

    Compute this small index once per shift. The masks exclude padding keys,
    avoiding a dense NxN attention mask or a compiled sparse CUDA extension.
    """
    cells = np.floor(xyz.cpu().numpy() * 4 + shift).astype(np.int32)
    ids = cells @ np.array([256, 16, 1], dtype=np.int32)
    order = np.argsort(ids)
    _, starts, lengths = np.unique(ids[order], return_index=True, return_counts=True)
    widths = 2 ** np.ceil(np.log2(lengths)).astype(int)
    groups = []
    for width in np.unique(widths):
        select = widths == width
        columns = np.arange(width)
        valid = columns < lengths[select, None]
        offsets = starts[select, None] + np.where(valid, columns, 0)
        indices = torch.as_tensor(order[offsets], device=xyz.device)
        mask = torch.as_tensor(valid, device=xyz.device)
        groups.append((indices, mask))
    return groups


def attention(w, x, heads=8, context=None, windows=None, native_rms=False):
    if context is None:
        q, k, v = w.linear("linear_qkv", x).chunk(3, dim=-1)
    else:
        q = w.linear("linear_q", w.norm("layernorm_q", x, 1e-5))
        k, v = w.linear("linear_kv", w.norm("layernorm_kv", context, 1e-5)).chunk(2, -1)
    if native_rms:
        # Apple's mesh decoder rounds the normalized activation before applying its scale.
        def rms(name, value):
            normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-8)
            return (normalized.to(value.dtype) * w[name + ".scale"]).to(v.dtype)

        q, k = rms("rmsnorm_q", q), rms("rmsnorm_k", k)
    else:
        q = w.rms("rmsnorm_q", q, 1e-8).to(v.dtype)
        k = w.rms("rmsnorm_k", k, 1e-8).to(v.dtype)
    if windows is None:
        out = attend(q, k, v, heads)
    else:
        out = torch.empty_like(q)
        for indices, valid in windows:
            local = attend(q[0, indices], k[0, indices], v[0, indices], heads, valid[:, None, None, :])
            out[0, indices[valid]] = local[valid]
    return w.linear("linear_out", out)


def sample(w, image, seed):
    """One mean-flow Euler step from t=0 to t=1 with the released EMA weights."""
    rng = torch.Generator(device=image.device).manual_seed(seed)
    noise = torch.randn((1, 8192, 32), generator=rng, device=image.device)
    z = w.linear("z_proj", noise) + w["pos_mtx"]
    cond = w.sub("cond_embedder.y_proj").mlp(image)
    times = []
    for name, t in (("start", 0), ("end", 1), ("delta", 1)):
        e = w.sub("time_embedder_dict.time_" + name)
        angles = e["freqs"] * t
        emb = torch.cat((angles.cos(), angles.sin()))[None]
        times.append(e.linear("mlp.2", F.silu(e.linear("mlp.0", emb))).expand(32, -1))
    time = torch.cat(times) + w["cond_pos_mtx"]
    x = torch.cat((z, cond, time[None]), 1)
    for i in range(30):
        b = w.sub(f"shared_blocks.{i}")
        x = x + b["attn_scale"] * attention(b.sub("attn"), b.rms("norm1", x), heads=24)
        y = b.rms("norm2", x)
        y = F.silu(b.linear("mlp.w1", y)) * b.linear("mlp.w3", y)
        x = x + b["mlp_scale"] * b.linear("mlp.w2", y)
    head = w.sub("modality_final_layers.0")
    velocity = head.linear("linear", head.rms("norm", x[:, :8192]))
    return (noise + velocity.float()) * 1.6464 + 0.0661


def fourier(pos, frequencies):
    phase = (pos[..., None] * frequencies).flatten(-2)
    return torch.cat((pos, phase.sin(), phase.cos()), -1)


def perceiver(w, x, latent, *, blocks, windows=None, heads=8, native_rms=False):
    for i in range(blocks):
        b = w.sub(f"blocks.{i}")
        kv = b.linear("kv_linear", latent) if windows else latent

        def feed_forward(layer, value):
            return layer.swiglu(value) if windows else layer.mlp(value)

        x = x + attention(b.sub("ca_layer"), x, heads=heads, context=kv, native_rms=native_rms)
        x = x + feed_forward(b.sub("ca_mlp"), b.norm("ca_ln", x))
        for j in range(2):
            y = b.norm(f"ln1_layers.{j}", x)
            x = x + attention(b.sub(f"sa_layers.{j}"), y, heads=heads, windows=windows[j] if windows else None, native_rms=native_rms)
            x = x + feed_forward(b.sub(f"mlp_layers.{j}"), b.norm(f"ln2_layers.{j}", x))
    return x


def sparse_structure(w, x):
    """TRELLIS 16³ → 64³ dense occupancy logits. Only the decoder is needed."""

    def conv(name, value):
        return F.conv3d(value, w[name + ".weight"], w[name + ".bias"], padding=1)

    def activation(name, value):
        return F.silu(w.norm(name, value.movedim(1, -1), 1e-5).movedim(-1, 1))

    x = conv("input_layer", x)
    for block in ("middle_block.0", "middle_block.1", *(f"blocks.{i}" for i in range(8))):
        if block in ("blocks.2", "blocks.5"):
            n = x.size(-1)
            y = conv(block + ".conv", x).reshape(1, -1, 2, 2, 2, n, n, n)
            x = y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(1, -1, n * 2, n * 2, n * 2)
        else:
            y = conv(block + ".conv1", activation(block + ".norm1", x))
            x = x + conv(block + ".conv2", activation(block + ".norm2", y))
    return conv("out_layer.2", activation("out_layer.0", x))[0, 0]


def occupied_cells(w, trellis, latent):
    axis = (torch.arange(16, device=latent.device) + 0.5) / 8 - 1
    grid = torch.cartesian_prod(axis, axis, axis)
    encoded = fourier(grid, w["net.zyx_pos_encoder.freq_bands"])
    x = w["net.init_query"].reshape(1, 4096, 512) + w.linear("net.init_query_linear", encoded)
    x = perceiver(w.sub("net.encoder"), x, w.linear("input_linear", latent), blocks=4)
    x = w.linear("final_layer.linear", w.norm("final_layer.norm_final", x))
    logits = sparse_structure(trellis, x.transpose(1, 2).reshape(1, 8, 16, 16, 16))
    voxels = (logits.permute(2, 1, 0) >= 0).nonzero()
    if not 0 < len(voxels) <= 32768:
        raise ValueError("No clear shape found. Try a single, well-lit object on a plain background.")
    return (voxels.float() + 0.5) / 32 - 1


def gaussians(w, latent, xyz):
    def output_mlp(name, value):
        layer = w.sub(name)
        h = layer.sub("1").swiglu(layer.norm("0", value))
        return layer.linear("2.linear", layer.norm("2.norm_final", h)).float()

    windows = [voxel_windows(xyz, shift) for shift in (0, 0.5)]
    x = w.linear("point_linear", fourier(xyz, w["xyz_encoding.freq_bands"]))
    x = output_mlp("point_mlp", x)[None]
    x = perceiver(w.sub("perceiver"), x, latent, blocks=6, windows=windows)
    shape = output_mlp("gs_output_shape_mlp", x).view(-1, 64, 10)
    color = output_mlp("gs_output_color_mlp", x).view(-1, 49)
    offset, rotation, scale = shape.split([3, 4, 3], dim=-1)
    centers = xyz[:, None] + (offset.sigmoid() * 2 - 1) * 0.05
    radii = ((scale.sigmoid() * 0.01).square() + 1e-6).sqrt()
    sh = color[:, 1:].reshape(-1, 16, 3)
    # PLY stores channel-major higher SH bands, raw opacity logits and log standard deviations.
    values = torch.cat(
        (
            centers.reshape(-1, 3),
            torch.zeros_like(sh[:, 0]),
            sh[:, 0],
            sh[:, 1:].transpose(1, 2).flatten(1),
            color[:, :1] + 0.1,
            radii.log().reshape(-1, 3),
            F.normalize(rotation.reshape(-1, 4), dim=-1),
        ),
        dim=1,
    )
    return values.cpu().numpy()


class FLiTo:
    def __init__(self, device):
        self.device = torch.device(device)
        ckpt = hf_hub_download(
            "apple/FLiTo", "flito_1step.ckpt", revision="71f2c7acec78052066baf44b5d54f5b305ed76d7"
        )
        state = torch.load(ckpt, mmap=True, weights_only=True, map_location="cpu")["state_dict"]
        required = (
            "patch_encoder.",
            "velocity_estimator_ema.module.",
            "pretrained_tokenizer.voxel_decoder.",
            "pretrained_tokenizer.gs_decoder.",
        )
        self.model = Weights({k: v.to(self.device) for k, v in state.items() if k.startswith(required)})
        del state
        dino = hf_hub_download(
            "timm/vit_large_patch14_reg4_dinov2.lvd142m",
            "model.safetensors",
            revision="f3c408e77602bb412aa65fb03dfa0d5f95cb3832",
        )
        trellis = hf_hub_download(
            "microsoft/TRELLIS-image-large",
            "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
            revision="25e0d31ffbebe4b5a97464dd851910efc3002d96",
        )
        self.dino = Weights({k: v.to(self.device) for k, v in load_file(dino).items()})
        self.trellis = Weights({k: v.float().to(self.device) for k, v in load_file(trellis).items()})

    @torch.inference_mode()
    def __call__(self, image, seed):
        return self.generate(image, seed)

    @torch.inference_mode()
    def generate(self, image, seed, *, sdf=False):
        rgba = torch.as_tensor(image, device=self.device).permute(2, 0, 1)[None].float() / 255
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            tokens = image_tokens(self.dino, self.model.sub("patch_encoder"), rgba)
            latent = sample(self.model.sub("velocity_estimator_ema.module"), tokens, seed)
            tokenizer = self.model.sub("pretrained_tokenizer")
            xyz = occupied_cells(tokenizer.sub("voxel_decoder"), self.trellis, latent)
            points = gaussians(tokenizer.sub("gs_decoder"), latent, xyz)
            if not sdf:
                return points

            checkpoint = hf_hub_download(
                "apple/FLiTo", "lito_new_ft_voxel.ckpt", revision="71f2c7acec78052066baf44b5d54f5b305ed76d7"
            )
            state = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")["state_dict"]
            prefix = "voxel_decoder."
            fine = {key[len(prefix):]: value.to(self.device) for key, value in state.items()
                    if key.startswith(prefix)}
            original = tokenizer.sub("voxel_decoder")
            expected = {key[len(original.prefix):] for key in original.state if key.startswith(original.prefix)}
            if set(fine) != expected:
                raise ValueError("The Apple fine-tuned voxel decoder checkpoint does not match FLiTo.")
            del state
            mesh_xyz = occupied_cells(Weights(fine), self.trellis, latent)
            return points, latent, mesh_xyz
