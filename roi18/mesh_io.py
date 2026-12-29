"""Read existing ShapeNet GT only. No dependency on a renderer or mesh metrics."""

from __future__ import annotations

from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np

from preprocess import index_shapenet_zip, shapenet_uids


def _mesh_file(root, synset, uid):
    for stem in (
        root / uid / uid,
        root / uid,
        root / synset / uid,
        root / synset / uid / "models" / "model_normalized",
        root / synset / uid / uid,
        root / synset / uid / "model",
        root / uid / "models" / "model_normalized",
    ):
        for extension in (".glb", ".obj", ".ply"):
            path = stem.with_suffix(extension)
            if path.is_file():
                return path
    return None


def reference(root, synset, uid, archives, stack):
    """Resolve extracted files or a synset archive without unpacking to disk."""
    candidates = list(shapenet_uids(uid))
    for candidate in candidates:
        path = _mesh_file(root, synset, candidate)
        if path is not None:
            return path
    if synset not in archives:
        path = root / f"{synset}.zip"
        if not path.is_file():
            return None
        try:
            archive = stack.enter_context(ZipFile(path))
            archives[synset] = archive, index_shapenet_zip(archive, synset)
        except BadZipFile as exc:
            raise ValueError(f"Invalid ShapeNet archive: {path}") from exc
    archive, index = archives[synset]
    for candidate in candidates:
        if candidate in index:
            return archive, index[candidate]
    return None


def sample_points(source, count, seed):
    """Sample by triangle area using only a local RNG, even on older trimesh."""
    import trimesh

    if isinstance(source, tuple):
        archive, member = source
        mesh = trimesh.load(
            BytesIO(archive.read(member)),
            file_type="obj",
            force="mesh",
            process=False,
            skip_materials=True,
        )
    else:
        mesh = trimesh.load(str(source), force="mesh", process=False)

    # Use the same random draws as seeded trimesh surface sampling. Read only
    # the chosen triangles, so a large mesh does not require a second copy.
    cdf = np.cumsum(mesh.area_faces, dtype=np.float64)
    if not cdf.size or not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
        raise ValueError("Mesh has no finite positive area")
    rng = np.random.default_rng(seed)
    idx = np.searchsorted(cdf, rng.random(count) * cdf[-1])
    triangles = mesh.vertices[mesh.faces[idx]]
    uv = rng.random((count, 2, 1))
    uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
    base = triangles[:, :1]
    return base[:, 0] + (uv * (triangles[:, 1:] - base)).sum(axis=1)
