"""Project an HCP-MMP 1.0 group atlas onto MinD-3D's fMRI-Shape image grid.

The bundled geometry/data_process folder provides both S1200 flat surfaces,
cortex masks and vc_roi.npz. Supply your own HCP-MMP fs_LR 32k .dlabel.nii.
Use this atlas only for subjects registered to this same fMRI-Shape layout.
G33 then fits a separate soft mask for each subject using training scans.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from preprocess import is_component
from train.roi_masks import ROI_NAMES, SIDE

NVERT = 32492


def read_labels(path):
    """Expand CIFTI grayordinates by explicit hemisphere and surface index."""
    import nibabel as nib

    img = nib.load(path)
    if not isinstance(img, nib.Cifti2Image) or img.ndim != 2 or img.shape[0] != 1:
        raise ValueError("Expected a single-map HCP-MMP CIFTI .dlabel.nii")
    labels, brain = (img.header.get_axis(i) for i in range(2))
    if not isinstance(labels, nib.cifti2.LabelAxis) or not isinstance(
        brain, nib.cifti2.BrainModelAxis
    ):
        raise ValueError("Expected label and brain model axes")
    table = labels.label[0]
    values = np.asanyarray(img.dataobj)[0]
    result = np.zeros((2, NVERT), np.uint8)
    for side, hemi in enumerate(("LEFT", "RIGHT")):
        name = f"CIFTI_STRUCTURE_CORTEX_{hemi}"
        if brain.nvertices.get(name) != NVERT:
            raise ValueError(f"{name} must use fs_LR 32k ({NVERT} vertices)")
        on_side = brain.name == name
        idx = brain.vertex[on_side]
        if np.unique(idx).size != idx.size or (idx < 0).any() or (idx >= NVERT).any():
            raise ValueError(f"Invalid vertex indices in {name}")
        for i, roi in enumerate(ROI_NAMES, 1):
            key = f"{hemi[0]}_{roi}_ROI"
            hits = [k for k, (label, _) in table.items() if label == key]
            if len(hits) != 1:
                raise ValueError(f"Expected one label named {key} in the CIFTI table")
            vertices = idx[values[on_side] == hits[0]]
            if not len(vertices):
                raise ValueError(f"No {key} vertices in {name}. Check hemisphere correspondence.")
            result[side, vertices] = i
    return result.ravel()


def _boundary(faces):
    """Trace the single closed perimeter of one S1200 flat hemisphere."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    neighbors = {}
    for a, b in edges[count == 1]:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if not neighbors or any(len(n) != 2 for n in neighbors.values()):
        raise ValueError("Expected a simple closed S1200 boundary")
    v = next(iter(neighbors))
    loop = []
    while v in neighbors:
        loop.append(v)
        a, b = neighbors.pop(v)
        v = a if a in neighbors else b
    if neighbors:
        raise ValueError("Unexpected disconnected boundary on S1200 surface")
    return loop


def flat_vertices(folder):
    """Reproduce the shared projection and first (cortical support) crop."""
    import nibabel as nib
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree

    points, active, borders, cortex = [], [], [], []
    for i, side in enumerate(("L", "R")):
        p, tri = nib.load(folder / f"S1200.{side}.flat.32k_fs_LR.surf.gii").agg_data()
        mask = nib.load(folder / f"cortex.{side}.func.gii").agg_data()
        if (
            p.shape != (NVERT, 3)
            or not np.isfinite(p).all()
            or mask.shape != (NVERT,)
            or not np.isin(mask, [0, 1]).all()
            or tri.ndim != 2
            or tri.shape[1] != 3
            or tri.min() < 0
            or tri.max() >= NVERT
        ):
            raise ValueError(f"Unexpected MinD-3D surface or cortex mask ({side})")
        p = p.copy()
        p[:, 0] -= p[:, 0].min() if i else p[:, 0].max()
        points.append(p)
        active.append(np.unique(tri) + i * NVERT)
        borders.append(p[_boundary(tri)])
        cortex.append(mask.astype(bool))

    xyz = np.vstack(points)
    lo, hi = xyz.min(0), xyz.max(0)
    dx, dy = (hi - lo)[:2]
    height = 1024
    width = int(dx / dy * height)
    if width != 2515:
        raise ValueError("Unexpected flat surface extent. Use MinD-3D's original S1200 files.")
    canvas = Image.new("L", (width, height))
    draw = ImageDraw.Draw(canvas)
    for outline in borders:
        xy = (outline - lo)[:, :2] * (height / dy)
        draw.polygon(xy.ravel().tolist(), fill=1)
    inside = np.asarray(canvas).T.astype(bool)
    grid = np.mgrid[lo[0] : hi[0] : width * 1j, lo[1] : hi[1] : height * 1j]
    valid = np.concatenate(active)
    tree = cKDTree(xyz[valid, :2])
    flat = np.full(inside.shape, -1, np.int32)
    flat[inside] = valid[tree.query(grid[:, inside].T)[1]]
    flat = flat.T[::-1]
    flat[~np.concatenate(cortex)[flat]] = -1
    y, x = np.nonzero(flat >= 0)
    # MinD-3D omits the last row and column at the first crop.
    flat = flat[y.min() : y.max(), x.min() : x.max()]
    with np.load(folder / "vc_roi.npz", allow_pickle=False) as data:
        vc = data["images"][0]
    if (
        vc.shape != (1023, 2514)
        or not np.isin(vc, [-1, 0, 1]).all()
        or not np.array_equal(flat >= 0, vc != 0)
    ):
        raise ValueError("Cortical support differs from vc_roi.npz. Verify the original assets.")
    return flat, vc == 1


def crop_visual(image, union):
    """Use the full visual union's crop and nearest sampling for discrete labels."""
    import cv2

    y, x = np.nonzero(union)
    if image.shape != union.shape or not len(x):
        raise ValueError("Expected matching maps and a non-empty visual union")
    window = np.s_[max(0, y.min() - 10) : y.max() + 11, max(0, x.min() - 1) : x.max() + 2]
    return cv2.resize(
        np.where(union, image, 0)[window].astype(np.uint8),
        (SIDE, SIDE),
        interpolation=cv2.INTER_NEAREST,
    )


def project(folder, dlabel):
    labels = read_labels(dlabel)
    flat, union = flat_vertices(folder)
    cmask = folder.parent / "cmask.npy"
    if cmask.is_file() and not np.array_equal(
        crop_visual(union, union), np.load(cmask, allow_pickle=False)
    ):
        raise ValueError("Resampled visual union differs from cmask.npy")
    combined = np.zeros((SIDE, SIDE), np.uint8)
    for i, hemisphere in enumerate(("L", "R")):
        active = (flat >= i * NVERT) & (flat < (i + 1) * NVERT)
        side = crop_visual(np.where(active, labels[flat], 0), union)
        for r, name in enumerate(ROI_NAMES, 1):
            if not (side == r).any():
                raise ValueError(
                    f"{hemisphere}_{name}_ROI is empty after projection. Verify atlas registration."
                )
        combined += side
    return np.stack([combined == i for i in range(1, len(ROI_NAMES) + 1)]).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-process",
        type=Path,
        required=True,
        help="Use geometry/data_process from this project",
    )
    parser.add_argument(
        "--dlabel",
        type=Path,
        required=True,
        help="CIFTI atlas with bilateral labels V1, V2, V3, V4, LO1 and LO2",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for <subject>.npz priors used by G33 --atlas-dir",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        required=True,
        help="Space-separated subjects, including any Bank peers",
    )
    args = parser.parse_args(argv)
    if len(set(args.subjects)) != len(args.subjects) or any(
        not is_component(sub) or sub == "vc_roi" or "," in sub for sub in args.subjects
    ):
        parser.error("Use distinct space-separated names such as sub-0001 sub-0006")
    atlas = project(args.data_process.expanduser(), args.dlabel.expanduser())
    out = args.out.expanduser()
    out.mkdir(exist_ok=True, parents=True)
    print(
        "Group atlas, pixels per ROI:", dict(zip(ROI_NAMES, atlas.sum((1, 2)).astype(int).tolist()))
    )
    for subject in args.subjects:
        path = out / f"{subject}.npz"
        np.savez_compressed(
            path,
            atlas=atlas,
            subject=subject,
            roi_names=ROI_NAMES,
            source=args.dlabel.name,
            space="MinD-3D fs_LR 32k group prior",
        )
        print(path)


if __name__ == "__main__":
    main()
