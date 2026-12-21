"""Projection tests. Set MIND3D_DATA_PROCESS to verify the actual MinD-3D grids."""

import importlib.util
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from project_atlas import (
    NVERT,
    ROI_NAMES,
    _boundary,
    crop_visual,
    flat_vertices,
    main,
    read_labels,
)
from train.roi_masks import read_atlas

GEOMETRY = Path(
    os.environ.get(
        "MIND3D_DATA_PROCESS", Path(__file__).resolve().parents[1] / "geometry" / "data_process"
    )
)
HAS_ATLAS_DEPS = all(importlib.util.find_spec(p) for p in ("nibabel", "cv2", "scipy", "PIL"))


def synthetic_dlabel(path, vertices, *, nvert=NVERT, missing=False):
    """Use deliberately reordered, non-contiguous vertex IDs and label codes."""
    import nibabel as nib

    regions = {}
    arrays = []
    brain = None
    # CIFTI order is deliberately right then left.
    for i, hemi in [(1, "RIGHT"), (0, "LEFT")]:
        axis = nib.cifti2.BrainModelAxis.from_surface(
            vertices[i], nvert, name=f"Cortex{hemi.title()}"
        )
        brain = axis if brain is None else brain + axis
        codes = 11 + np.arange(6) * 3 + 100 * i
        for r, code in zip(ROI_NAMES, codes):
            regions[int(code)] = (f"{hemi[0]}_{r}_ROI", (1.0, 0.0, 0.0, 1.0))
        arrays.append(codes[np.arange(len(vertices[i])) % len(codes)])
    if missing:
        del regions[11]
    labels = nib.cifti2.LabelAxis(["synthetic"], [regions])
    header = nib.cifti2.Cifti2Header.from_axes([labels, brain])
    nib.save(nib.Cifti2Image(np.concatenate(arrays)[None].astype(np.int32), header=header), path)


@unittest.skipUnless(HAS_ATLAS_DEPS, "optional neuroimaging packages unavailable")
class ProjectionTests(unittest.TestCase):
    def test_cifti_and_bilateral_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.dlabel.nii"
            left = np.array([8, 3, 40, 9, 2, 0])
            right = np.array([100, 10, 2, 26, 34, 3])
            synthetic_dlabel(path, [left, right])
            raw = read_labels(path)
            self.assertEqual(np.count_nonzero(raw), 12)
            np.testing.assert_array_equal(raw[left], np.arange(1, 7))
            np.testing.assert_array_equal(raw[NVERT + right], np.arange(1, 7))
            grid = np.vstack([left, NVERT + right])
            flat = grid.repeat(30, axis=0).repeat(10, axis=1)
            with patch("project_atlas.flat_vertices", return_value=(flat, flat >= 0)):
                main(
                    [
                        "--data-process",
                        str(Path(tmp) / "data_process"),
                        "--dlabel",
                        str(path),
                        "--subjects",
                        "sub-0001",
                        "sub-0006",
                        "--out",
                        tmp,
                    ]
                )
            for sub in ("sub-0001", "sub-0006"):
                prior, _ = read_atlas(Path(tmp) / f"{sub}.npz", sub)
                self.assertTrue((prior.sum(axis=1) > 0).all())
                np.testing.assert_allclose(prior.sum(axis=0), 1)
            synthetic_dlabel(path, [left, right], missing=True)
            with self.assertRaisesRegex(ValueError, "L_V1_ROI"):
                read_labels(path)
            synthetic_dlabel(path, [left, right], nvert=NVERT + 1)
            with self.assertRaisesRegex(ValueError, "fs_LR"):
                read_labels(path)

    def test_crop_uses_union_and_fixed_margins(self):
        labels = np.full((300, 300), 5, dtype=np.uint8)
        union = np.zeros_like(labels, dtype=bool)
        union[20:256, 11:265] = True
        union[100, 100] = False
        got = crop_visual(labels, union)
        np.testing.assert_array_equal(got, 5 * union[10:266, 10:266])
        self.assertEqual(set(_boundary(np.array([[0, 1, 2], [2, 1, 3]]))), {0, 1, 2, 3})

    @unittest.skipUnless(GEOMETRY.is_dir(), "requires original MinD-3D assets")
    def test_original_geometry_with_synthetic_labels(self):
        folder = GEOMETRY
        flat, union = flat_vertices(folder)
        self.assertEqual(flat.shape, (1023, 2514))
        self.assertEqual(int(union.sum()), 244433)
        mask = folder.parent / "cmask.npy"
        if mask.is_file():
            np.testing.assert_array_equal(
                crop_visual(union, union), np.load(mask, allow_pickle=False)
            )
        vertices = np.unique(flat[union])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.dlabel.nii"
            synthetic_dlabel(
                path, [vertices[vertices < NVERT], vertices[vertices >= NVERT] - NVERT]
            )
            main(
                [
                    "--data-process",
                    str(folder),
                    "--dlabel",
                    str(path),
                    "--subjects",
                    "sub-0001",
                    "--out",
                    tmp,
                ]
            )
            with np.load(Path(tmp) / "sub-0001.npz", allow_pickle=False) as data:
                atlas = data["atlas"]
                self.assertEqual(atlas.shape, (6, 256, 256))
                np.testing.assert_array_equal(atlas.sum(axis=0), crop_visual(union, union))


if __name__ == "__main__":
    unittest.main()
