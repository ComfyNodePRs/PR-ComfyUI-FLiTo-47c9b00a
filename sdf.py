# Copyright (C) 2026 Apple Inc. All Rights Reserved.
# Adapted from LiTo's point_decoder, sparse_mesh_head, cube2mesh_box and sdf_mesh.
# See NOTICE.md and licenses/ for the original source and license terms.
"""Apple's native LiTo SDF mesh decoder using PyTorch and FlexiCubes."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from .flito import Weights, fourier, perceiver, voxel_windows
from .formats import glb_bytes
from .sdf_flexicubes.flexicubes import FlexiCubes

RESOLUTION = 256
CUBE_CORNERS = torch.tensor(
    [[0,0,0], [1,0,0], [0,1,0], [1,1,0], [0,0,1], [1,0,1], [0,1,1], [1,1,1]],
    dtype=torch.int32,
)


def group_norm(w, features):
    return F.group_norm(features.t()[None], 32, w["weight"], w["bias"], eps=1e-5)[0].t()


def subdivide(features, coords):
    offsets = torch.cartesian_prod(*[torch.arange(2, device=coords.device, dtype=coords.dtype)] * 3)
    coords = (coords[:, None] * 2 + offsets[None]).reshape(-1, 3)
    return features.repeat_interleave(8, dim=0), coords


def sparse_conv(w, features, coords):
    """Apple's PyTorch reference submanifold convolution (KRSC weights)."""
    weight, bias = w["conv.weight"], w["conv.bias"]
    if weight.shape[1] == 1:
        # Matches TRELLIS v1's 1x1x1 spconv projection and Apple's reference.
        return features @ weight.reshape(weight.shape[-1], weight.shape[0]) + bias

    size = weight.shape[1]
    radius = size // 2
    xyz = coords.long() + radius + 1
    span = int(coords.max()) + 2 * radius + 2

    def encode(x):
        return (x[:, 0] * span + x[:, 1]) * span + x[:, 2]

    keys = encode(xyz)
    order = keys.argsort()
    ordered = keys[order]
    out = features.new_zeros((len(features), weight.shape[0]))
    for x in range(size):
        for y in range(size):
            for z in range(size):
                delta = xyz.new_tensor([x-radius, y-radius, z-radius])
                query = encode(xyz + delta)
                pos = torch.searchsorted(ordered, query).clamp(max=len(keys)-1)
                found = ordered[pos] == query
                out[found] += features[order[pos[found]]] @ weight[:, x, y, z].t()
    return out + bias


def upsample(w, features, coords):
    activated = F.silu(group_norm(w.sub("act_layers.0"), features))
    activated, children = subdivide(activated, coords)
    skip, _ = subdivide(features, coords)
    h = sparse_conv(w.sub("out_layers.0"), activated, children)
    h = F.silu(group_norm(w.sub("out_layers.1"), h))
    h = sparse_conv(w.sub("out_layers.3"), h, children)
    return h + sparse_conv(w.sub("skip_connection"), skip, children), children


@torch.inference_mode()
def mesh_features(w, latent, xyz):
    coords = ((xyz + 1) * 32 - 0.5).round().to(torch.int32)
    with torch.autocast(latent.device.type, dtype=torch.bfloat16):
        windows = [voxel_windows(xyz, shift) for shift in (0, 0.5)]
        x = w.linear("point_linear", fourier(xyz, w["xyz_encoding.freq_bands"]))
        mlp = w.sub("point_mlp")
        x = mlp.sub("1").swiglu(mlp.norm("0", x))
        x = mlp.linear("2.linear", mlp.norm("2.norm_final", x))[None]
        x = perceiver(w.sub("perceiver"), x, latent, blocks=6, windows=windows,
                      heads=16, native_rms=True)[0]
        original_dtype = x.dtype
        with torch.autocast(latent.device.type, enabled=False):
            x = x.float()
            for index in range(2):
                x, coords = upsample(w.sub(f"upsample.{index}"), x, coords)
        features = w.linear("out_layer", x.to(original_dtype)).float()
    return coords, features


def unique_rows(rows, return_counts=False):
    """Lexicographic unique of non-negative integer rows, as in Apple's cropped extractor."""
    base = int(rows.max()) + 1 if len(rows) else 1
    if base ** rows.shape[1] >= 2**63:
        raise ValueError("FlexiCubes grid index exceeds int64.")
    key = rows[:, 0].long()
    for column in range(1, rows.shape[1]):
        key = key * base + rows[:, column]
    result = torch.unique(key, sorted=True, return_inverse=True, return_counts=return_counts)
    rest = result[0]
    digits = []
    for _ in range(rows.shape[1]):
        digits.append(rest % base)
        rest = rest // base
    unique = torch.stack(digits[::-1], dim=1).to(rows.dtype)
    return (unique, *result[1:])


class FlexiCubesUniqueRows(FlexiCubes):
    """Apple's faster equivalent edge indexing for the cropped FlexiCubes mesh."""
    @torch.no_grad()
    def _identify_surf_edges(self, scalar_field, cube_idx, surf_cubes):
        occupied = scalar_field < 0
        edges = cube_idx[surf_cubes][:, self.cube_edges].reshape(-1, 2)
        unique_edges, inverse, counts = unique_rows(edges, return_counts=True)
        unique_edges = unique_edges.long()
        mask = occupied[unique_edges.flatten()].reshape(-1, 2).sum(-1) == 1
        mapping = torch.full((len(unique_edges),), -1, dtype=torch.long, device=cube_idx.device)
        mapping[mask] = torch.arange(mask.sum(), device=cube_idx.device)
        return unique_edges[mask], mapping[inverse], counts[inverse], mask[inverse]


@lru_cache(maxsize=4)
def flexicubes(device):
    return FlexiCubesUniqueRows(device=device)


@torch.inference_mode()
def extract_mesh(coords, features):
    """Apple's cropped 256-cube extraction, without allocating unused dense-grid tables."""
    res = RESOLUTION
    device = features.device
    corners = CUBE_CORNERS.to(coords)
    sdf = features[:, :8].reshape(-1, 8, 1) - 1.0 / res
    deform = features[:, 8:32].reshape(-1, 8, 3)
    weights = features[:, 32:53]
    color = features[:, 53:].reshape(-1, 8, 6)
    corner_features = torch.cat((sdf, deform, color), dim=-1).reshape(-1, 10)
    vertices = (coords[:, None] + corners[None]).reshape(-1, 3)
    vertices, inverse = unique_rows(vertices)
    averaged = torch.zeros(len(vertices), 10, device=device)
    averaged = torch.scatter_reduce(
        averaged, 0, inverse[:, None].expand(-1, 10), corner_features,
        reduce="mean", include_self=False,
    )

    lo = (coords.min(0).values.long() - 2).clamp(min=0)
    hi = (coords.max(0).values.long() + 2).clamp(max=res-1)
    cube_shape = (hi-lo+1).tolist()
    vertex_shape = [side+1 for side in cube_shape]
    vertex_grid = torch.zeros(*vertex_shape, 10, device=device)
    vertex_grid[..., 0] = 1
    relative = vertices.long() - lo
    vertex_grid[relative[:, 0], relative[:, 1], relative[:, 2]] = averaged
    vertex_grid = vertex_grid.reshape(-1, 10)
    weight_grid = torch.zeros(*cube_shape, 21, device=device)
    relative = coords.long() - lo
    weight_grid[relative[:, 0], relative[:, 1], relative[:, 2]] = weights
    weight_grid = weight_grid.reshape(-1, 21)

    axes = [torch.arange(side, device=device) for side in vertex_shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) + lo
    deformed = (grid / res - 0.5 + (1-1e-8) / (res*2) * torch.tanh(vertex_grid[:, 1:4])) * 2
    vertex_ids = torch.arange(np.prod(vertex_shape), device=device).reshape(vertex_shape)
    base = vertex_ids[:cube_shape[0], :cube_shape[1], :cube_shape[2]].reshape(-1)
    offset = (corners[:, 0] * vertex_shape[1] + corners[:, 1]) * vertex_shape[2] + corners[:, 2]
    cube_idx = base[:, None] + offset[None]
    v, f, _, _ = flexicubes(str(device))(
        voxelgrid_vertices=deformed, scalar_field=vertex_grid[:, 0],
        cube_idx=cube_idx, resolution=cube_shape, beta=weight_grid[:, :12],
        alpha=weight_grid[:, 12:20], gamma_f=weight_grid[:, 20],
        voxelgrid_colors=vertex_grid[:, 4:], training=False,
    )
    if not len(v) or not len(f) or not torch.isfinite(v).all():
        raise ValueError("Apple SDF produced no valid mesh. Try a different image or seed.")
    return v.float().cpu().numpy(), f.long().cpu().numpy()


def bake_rgb(vertices, points):
    from scipy.spatial import cKDTree

    k = min(8, len(points))
    dist, idx = cKDTree(points[:, :3]).query(vertices.astype(np.float64), k=k, workers=-1)
    dist, idx = dist.reshape(len(vertices), k), idx.reshape(len(vertices), k)
    rgb = np.clip(points[:, 6:9] * 0.28209479177387814 + 0.5, 0, 1)
    opacity = 1 / (1 + np.exp(-np.clip(points[:, 54], -80, 80)))
    weights = opacity[idx] / (dist + 1e-3)
    return ((weights[..., None] * rgb[idx]).sum(1) / np.maximum(weights.sum(1, keepdims=True), 1e-8)).astype(np.float32)


@torch.inference_mode()
def decode_sdf(points, latent, xyz):
    checkpoint = hf_hub_download(
        "apple/FLiTo", "flito_1step.ckpt", revision="71f2c7acec78052066baf44b5d54f5b305ed76d7"
    )
    state = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")["state_dict"]
    prefix = "pretrained_tokenizer.mesh_decoder."
    weights = Weights({k[len(prefix):]: v.to(latent.device) for k, v in state.items() if k.startswith(prefix)})
    del state
    coords, features = mesh_features(weights, latent, xyz)
    del weights
    torch.cuda.empty_cache()
    vertices, faces = extract_mesh(coords, features)
    del coords, features
    colors = bake_rgb(vertices, points)
    # Native LiTo is Z-up; glTF uses Y-up. This places the model upright in ComfyUI.
    rotation = np.array([[1,0,0], [0,0,1], [0,-1,0]], dtype=np.float32)
    return glb_bytes(vertices @ rotation.T, faces, colors)
