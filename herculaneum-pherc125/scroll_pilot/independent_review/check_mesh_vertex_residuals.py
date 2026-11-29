"""Compare the CT minima with signed displacements of the coarse vertices."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gaussian_mesh_control import HERE, WORK, smooth_mesh
from quantify_mesh_grid import WINDOW
from render_target import load_mesh


def main():
    window = json.loads((WINDOW / "provenance.json").read_text())
    mesh, meta = load_mesh(WORK.parent / window["mesh"])
    gaussian = json.loads((HERE / "gaussian_positions_provenance.json").read_text())
    smoothed = smooth_mesh(mesh, gaussian["coarse_mesh_gaussian_sigma_vertices"])
    row_tangent, col_tangent = np.gradient(smoothed, axis=(0, 1))
    normals = np.cross(row_tangent, col_tangent)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    residual = np.sum((mesh - smoothed) * normals, axis=-1)
    dots = json.loads((HERE / "mesh_grid_artifact.json").read_text())
    origin = np.array(window["shape"][1:]) // 2
    scale = np.asarray(meta["scale"][::-1])
    affine_offset = np.array(window["mesh_center_yx"])
    groups = {}
    for offset, evidence in dots["depths"].items():
        pixel = np.asarray(evidence["minima_yx"])
        vertex = np.rint(affine_offset + (pixel - origin) * scale).astype(int)
        displacement = residual[tuple(vertex.T)]
        groups[offset] = {
            "count": len(pixel), "vertex_yx": vertex.tolist(), "signed_displacement_voxels": displacement.tolist(),
            "median_displacement_voxels": float(np.median(displacement)),
            "matched_minus_plus_offset_sign": int((int(offset) * displacement > 0).sum()),
        }
    (HERE / "mesh_vertex_residuals.json").write_text(json.dumps(groups, indent=2) + "\n")

    vertices = np.concatenate([np.array(g["vertex_yx"]) for g in groups.values()])
    y0, x0 = vertices.min(axis=0) - 1
    y1, x1 = vertices.max(axis=0) + 2
    figure, axes = plt.subplots(1, 2, figsize=(8.7, 4.2), width_ratios=[1, 1.45], layout="constrained")
    figure.suptitle("PHerc. 125 · Dark CT dots follow the direction of mesh bumps", x=0.022, ha="left", weight="bold")
    shade = axes[0].imshow(residual[y0:y1, x0:x1], cmap="RdBu_r", vmin=-4.5, vmax=4.5, interpolation="nearest",
                          extent=(x0-0.5, x1-0.5, y1-0.5, y0-0.5))
    axes[0].set(xlabel="Mesh column", ylabel="Mesh row", title="Signed displacement")
    figure.colorbar(shade, ax=axes[0], label="Voxels", fraction=0.06)

    rng = np.random.default_rng(0)
    for index, (depth, group) in enumerate(groups.items()):
        color = "#336d99" if int(depth) < 0 else "#a9443d"
        vertex = np.asarray(group["vertex_yx"])
        axes[0].scatter(vertex[:, 1], vertex[:, 0], edgecolor="#eceddf", facecolor="none", s=19)
        value = np.asarray(group["signed_displacement_voxels"])
        vertical = index + rng.uniform(-0.13, 0.13, len(value))
        axes[1].scatter(value, vertical, color=color, s=23, alpha=0.65)
        axes[1].scatter([np.median(value)], [index], marker="D", edgecolor="black", facecolor="white", s=35)
    names = [f"{int(depth):+} voxels" for depth in groups]
    axes[1].axvline(0, linewidth=1, linestyle=":", color="#777777")
    axes[1].set(yticks=np.arange(len(groups)), yticklabels=names, ylim=(-0.4, len(groups)-0.6),
                xlim=(-4.4, 4.4), xlabel="Vertex displacement along the normal (voxels)", title="Nearest vertices to dots")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.2)
    figure.savefig(HERE / "pherc125_mesh_vertex_residuals.png", dpi=160, facecolor="white")
    print({depth: (group["matched_minus_plus_offset_sign"], group["count"], group["median_displacement_voxels"])
           for depth, group in groups.items()})


if __name__ == "__main__":
    main()
