# Inference implementation adapted from the townbox/FLiTo research demo.
# See NOTICE.md and licenses/ for attribution and upstream license terms.
"""Binary PLY export for Gaussian splats."""


import io
import json
import struct
from typing import Optional

import numpy as np


def write_ply(path, points):
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(3)]
    fields += [f"f_rest_{i}" for i in range(45)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    if points.shape != (len(points), len(fields)):
        raise ValueError("Unexpected Gaussian layout.")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property float {name}" for name in fields]
    with open(path, "wb") as file:
        file.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        points.astype("<f4", copy=False).tofile(file)


# GLB export adapted from Apple's lito.models.sdf_mesh. See NOTICE.md.
def vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """
    Area-weighted vertex normals: the sum of the adjacent faces' (v1 - v0) x (v2 - v0), normalized.

    Args:
        vertices: (v, 3)
        faces: (f, 3)

    Returns:
        (v, 3) float32 unit vectors; (0, 0, 1) at vertices without area (glTF requires unit normals).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # (f, 3), length = 2 area
    n = np.zeros_like(v)  # (v, 3)
    for axis in range(3):
        for corner in range(3):
            n[:, axis] += np.bincount(f[:, corner], weights=face_n[:, axis], minlength=len(v))
    length = np.linalg.norm(n, axis=1, keepdims=True)  # (v, 1)
    out = np.where(length > 0, n / np.maximum(length, 1e-300), np.array([0.0, 0.0, 1.0]))
    return out.astype(np.float32)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """The sRGB transfer function's inverse (IEC 61966-2-1), elementwise on values in [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def glb_bytes(
    vertices_lito: np.ndarray,
    faces: np.ndarray,
    vertex_rgb: Optional[np.ndarray],
) -> bytes:
    """
    The GLB of an SDF mesh (binary glTF 2.0, glTF's Y-up frame): positions, unit vertex normals (smooth shading), and
    vertex colours (COLOR_0, linear: the display colours through sRGB -> linear) or a neutral grey; one double-sided
    material (metallic 0, roughness 0.8).

    Args:
        vertices_lito: (v, 3) LiTo frame.
        faces: (f, 3)
        vertex_rgb: (v, 3) [0, 1] display colours, or None.

    Returns:
        the .glb bytes.
    """
    vertices = np.ascontiguousarray(vertices_lito, dtype=np.float32)  # (v, 3)
    normals = vertex_normals(vertices=vertices, faces=faces)  # (v, 3)
    binary, views, accessors = io.BytesIO(), [], []

    def accessor(array: np.ndarray, target: int, bounds: bool = False) -> int:
        """Append a tightly packed accessor (float32, or uint32 for indices); returns its index."""
        is_int = np.issubdtype(array.dtype, np.integer)
        data = np.ascontiguousarray(array, dtype=np.uint32 if is_int else np.float32)
        while binary.tell() % 4:
            binary.write(b"\x00")
        views.append(dict(buffer=0, byteOffset=binary.tell(), byteLength=data.nbytes, target=target))
        binary.write(data.tobytes())
        k = 1 if data.ndim == 1 else data.shape[1]
        acc = dict(
            bufferView=len(views) - 1,
            componentType=5125 if is_int else 5126,
            count=int(data.shape[0]),
            type={1: "SCALAR", 3: "VEC3", 4: "VEC4"}[k],
        )
        if bounds:
            acc.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    attributes = dict(POSITION=accessor(vertices, 34962, bounds=True), NORMAL=accessor(normals, 34962))
    if vertex_rgb is not None:
        rgba = np.concatenate([srgb_to_linear(vertex_rgb), np.ones((len(vertices), 1))], axis=1)  # (v, 4)
        attributes["COLOR_0"] = accessor(rgba, 34962)
        base = [1.0, 1.0, 1.0, 1.0]
    else:
        base = [*srgb_to_linear(np.array([0.72, 0.72, 0.72])).tolist(), 1.0]
    indices = accessor(np.asarray(faces).reshape(-1), 34963)
    while binary.tell() % 4:
        binary.write(b"\x00")
    gltf = dict(
        asset=dict(version="2.0", generator="lito sdf_mesh"),
        buffers=[dict(byteLength=binary.tell())],
        bufferViews=views,
        accessors=accessors,
        materials=[
            dict(
                name="vertex_colour" if vertex_rgb is not None else "neutral",
                pbrMetallicRoughness=dict(baseColorFactor=base, metallicFactor=0.0, roughnessFactor=0.8),
                doubleSided=True,
            )
        ],
        meshes=[dict(name="sdf_mesh", primitives=[dict(attributes=attributes, indices=indices, material=0, mode=4)])],
        nodes=[dict(mesh=0, name="sdf_mesh")],
        scenes=[dict(nodes=[0])],
        scene=0,
    )
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob = binary.getvalue()
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    return out + struct.pack("<II", len(blob), 0x004E4942) + blob
