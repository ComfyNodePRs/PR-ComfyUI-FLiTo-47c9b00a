# Inference implementation adapted from the townbox/FLiTo research demo.
# See NOTICE.md and licenses/ for attribution and upstream license terms.
"""Binary PLY export for Gaussian splats."""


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
