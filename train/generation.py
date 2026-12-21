"""A12 brightness correction and six-view rendering for generated GLB files."""

from __future__ import annotations

import io
import json
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from preprocess import is_component, read_uids, target_brightness
from train.run_io import fingerprint, record_run, write_report


def next_gain(previous, target, measured, p99, k_max=3.0):
    """Return cumulative gain for the ORIGINAL mesh, uncapped gain and ceiling."""
    if not all(math.isfinite(x) for x in (previous, target, measured, p99, k_max)):
        raise ValueError("Non-finite brightness data")
    if min(previous, target, k_max) <= 0 or min(measured, p99) < 0:
        raise ValueError("Invalid brightness data")
    raw = previous * target / max(measured, 1e-3)
    cap = min(k_max, 1.0 / max(p99, 1e-6))
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError("Invalid brightness gain")
    return min(raw, cap), raw, cap


def _read_glb(path):
    """Read TRELLIS GLB 2.0 with one JSON chunk and one embedded binary buffer."""
    raw = Path(path).read_bytes()
    if len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError(f"Invalid GLB header in {path}")
    size, kind = struct.unpack_from("<I4s", raw, 12)
    if kind != b"JSON" or size % 4 or 28 + size > len(raw):
        raise ValueError(f"Invalid GLB JSON chunk in {path}")
    doc = json.loads(raw[20 : 20 + size])
    length, kind = struct.unpack_from("<I4s", raw, 20 + size)
    buffers = doc.get("buffers", [])
    if (
        kind != b"BIN\0"
        or length % 4
        or 28 + size + length != len(raw)
        or len(buffers) != 1
        or "uri" in buffers[0]
        or not 0 <= length - buffers[0].get("byteLength", -1) <= 3
    ):
        raise ValueError(f"Expected one embedded binary buffer in {path}")
    return doc, memoryview(raw)[28 + size :]


def _glb_bytes(doc, binary):
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    return b"".join(
        (
            struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)),
            struct.pack("<I4s", len(header), b"JSON"),
            header,
            struct.pack("<I4s", len(binary), b"BIN\0"),
            binary,
        )
    )


def _base_textures(path, doc, binary):
    """Yield each embedded image once and all base color slots that reference it."""
    from PIL import Image

    def lookup(table, index):
        items = doc.get(table, [])
        if type(index) is not int or not 0 <= index < len(items):
            raise ValueError(f"Invalid GLB {table} index {index!r} in {path}")
        return items[index]

    if not doc.get("materials"):
        raise ValueError(f"Missing GLB materials in {path}")
    by_image = {}
    for material in doc.get("materials", []):
        slot = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if slot is None:
            continue
        texture = lookup("textures", slot.get("index"))
        source = texture.get("source")
        lookup("images", source)
        if texture.get("extensions"):
            raise ValueError(f"Unsupported base color texture extension in {path}")
        by_image.setdefault(source, []).append(slot)
    for index, slots in by_image.items():
        image = doc["images"][index]
        view = lookup("bufferViews", image.get("bufferView"))
        start, length = view.get("byteOffset", 0), view.get("byteLength", 0)
        if (
            "uri" in image
            or view.get("buffer", 0) != 0
            or start < 0
            or length <= 0
            or start + length > doc["buffers"][0]["byteLength"]
        ):
            raise ValueError(f"Invalid embedded texture {index} in {path}")
        try:
            with Image.open(io.BytesIO(binary[start : start + length])) as im:
                rgba = np.array(im.convert("RGBA"))
        except OSError as exc:
            raise ValueError(f"Unreadable texture {index} in {path}") from exc
        if not rgba[..., 3].any():
            raise ValueError(f"Fully transparent texture {index} in {path}")
        yield image, slots, rgba


def _base_factors(doc):
    """glTF factors are linear. Never scale a textured material a second time."""
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        if pbr.get("baseColorTexture") is None:
            factor = pbr.get("baseColorFactor")
            if (
                not isinstance(factor, list)
                or len(factor) != 4
                or not all(isinstance(x, (float, int)) and 0 <= x <= 1 for x in factor)
            ):
                raise ValueError("Expected embedded base color texture or RGBA baseColorFactor.")
            yield factor


def _linear_rgb_table():
    x = np.arange(256, dtype=np.float64) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def tex_p99(path, percentile=99):
    """Percentile over pooled linear R, G, B channels of nontransparent pixels."""
    if not 0 <= percentile <= 100:
        raise ValueError("Texture percentile must be between 0 and 100")
    doc, binary = _read_glb(path)
    # A histogram avoids expanding large texture atlases into float arrays.
    histogram = np.zeros(256, dtype=np.int64)
    for _, _, rgba in _base_textures(path, doc, binary):
        values = rgba[..., :3][rgba[..., 3] > 0]
        histogram += np.bincount(values.ravel(), minlength=256)
    linear = _linear_rgb_table()
    factors = [channel for factor in _base_factors(doc) for channel in factor[:3]]
    if factors:
        linear = np.concatenate((linear, factors))
        histogram = np.concatenate((histogram, np.ones(len(factors), dtype=np.int64)))
        order = np.argsort(linear)
        linear, histogram = linear[order], histogram[order]
    rank = (histogram.sum() - 1) * float(percentile) / 100
    low, high = np.searchsorted(histogram.cumsum(), [int(rank), math.ceil(rank)], side="right")
    return float(linear[low] + (linear[high] - linear[low]) * (rank - int(rank)))


def scale_glb(source, target, k):
    """Apply a linear-light gain to embedded base colors, preserving the source."""
    from PIL import Image

    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("A12 needs a separate GLB output path")
    if not math.isfinite(k) or k <= 0:
        raise ValueError(f"Invalid GLB gain {k} for {source}")
    doc, original = _read_glb(source)
    linear = np.clip(_linear_rgb_table() * k, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    table = (srgb * 255 + 0.5).astype(np.uint8)
    binary = bytearray(original)
    count = 0
    for factor in _base_factors(doc):
        factor[:3] = [min(channel * k, 1.0) for channel in factor[:3]]
    for count, (image, slots, rgba) in enumerate(_base_textures(source, doc, original), 1):
        if k == 1:
            continue
        rgba[..., :3] = table[rgba[..., :3]]
        stream = io.BytesIO()
        Image.fromarray(rgba).save(stream, format="PNG")
        data = stream.getvalue()
        # Append rather than repack. A normal map or other material property may
        # share the original texture, image, or even the same buffer view.
        binary.extend(b"\0" * (-len(binary) % 4))
        view_idx = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        image_idx = len(doc["images"])
        doc["images"].append({**image, "bufferView": view_idx, "mimeType": "image/png"})
        updated = {}
        for slot in slots:
            index = slot["index"]
            if index not in updated:
                updated[index] = len(doc["textures"])
                doc["textures"].append({**doc["textures"][index], "source": image_idx})
            slot["index"] = updated[index]
    doc["buffers"][0]["byteLength"] = len(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(original.obj if k == 1 else _glb_bytes(doc, binary))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return count


def _source_meshes(source):
    """Use the recorded generation order when a UID file accompanies the meshes."""
    files = {
        path.stem: path
        for path in sorted(source.glob("*/*.glb"))
        if path.is_file() and path.parent.name == path.stem and is_component(path.stem)
    }
    if not files:
        raise FileNotFoundError(f"No <uid>/<uid>.glb files under {source}")
    names = source.parent / "uids.txt"
    if names.is_file():
        uids = read_uids(names)
        if set(files) != set(uids):
            raise ValueError(f"Generated meshes in {source} do not match {names}.")
        files = {uid: files[uid] for uid in uids}
    return files


def run_a12(args):
    """Calibrate on training foreground only. Render raw and final meshes for evaluation."""
    import evaluate

    source, root = args.glb, args.out / "external"
    if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(
        root.resolve()
    ):
        raise ValueError("Keep the A12 output separate from the source mesh directory.")
    if (
        args.iterations < 1
        or not 0 < args.k_max < math.inf
        or not 0 < args.percentile <= 100
        or not 0 <= args.view < 6
        or not 0 <= args.alpha_threshold < 255
        or not 0 < args.stimulus_threshold <= 255
        or args.res < 8
        or args.res % 8
        or not -90 < args.elev < 90
        or getattr(args, "views", 6) != 6
    ):
        raise ValueError("Invalid A12 parameters. Use six views and a resolution divisible by 8.")
    files = _source_meshes(source)
    hold = getattr(args, "hold", 0.0)
    target = target_brightness(
        args.data_root, args.frames, args.view, args.stimulus_threshold, hold=hold
    )
    if not math.isfinite(target) or target <= 0:
        raise ValueError("A12 requires a positive, finite mean training brightness.")
    record_run(
        root,
        {
            "source": str(source.resolve()),
            "sha256": fingerprint(files.values()),
            "target": target,
            "hold": hold,
            "iterations": args.iterations,
            "k_max": args.k_max,
            "percentile": args.percentile,
            "view": args.view,
            "alpha_threshold": args.alpha_threshold,
            "stimulus_threshold": args.stimulus_threshold,
            "rendering": {"res": args.res, "elev": args.elev, "views": 6},
        },
    )
    (root / "uids.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    rows = {uid: {"p99": tex_p99(path, args.percentile), "k": 1.0} for uid, path in files.items()}
    summary = {"n": len(files), "target": target, "rounds": []}
    for index in range(args.iterations + 1):
        folder = root / f"round_{index}"
        meshes = source if index == 0 else folder / "meshes"
        print(f"[A12] Round {index}/{args.iterations} | {folder}", flush=True)
        if index:
            # Cumulative gain is relative to the raw mesh. Keep geometry and alpha intact.
            for uid, path in files.items():
                row = rows[uid]
                k, raw, cap = next_gain(row["k"], target, row["brightness"], row["p99"], args.k_max)
                row.update(k=k, k_raw=raw, cap=cap, capped=raw > cap)
                scale_glb(path, meshes / uid / path.name, k)

        # The renderer starts at azimuth zero in its own view numbering. A single
        # view is sufficient only for an intermediate round calibrated on view 0.
        views = 6 if index in (0, args.iterations) or args.view else 1
        render = folder / "render"
        evaluate.render_views(
            SimpleNamespace(glb=meshes, out=render, views=views, res=args.res, elev=args.elev)
        )
        for uid, row in rows.items():
            brightness = evaluate.render_brightness(
                render / uid / f"{args.view}.png", args.alpha_threshold
            )
            row.update(brightness=brightness, residual=brightness - target)
        write_report(folder / "brightness.json", rows)
        report = {
            "round": index,
            "mean_brightness": float(np.mean([r["brightness"] for r in rows.values()])),
            "mae": float(np.mean([abs(r["residual"]) for r in rows.values()])),
            "capped_fraction": float(np.mean([r.get("capped", False) for r in rows.values()])),
        }
        summary["rounds"].append(report)
        write_report(root / "summary.json", summary)
        print(f"[A12] Target={target:.3f} | MAE={report['mae']:.3f}", flush=True)

    print(f"A12_DONE | {root / 'summary.json'}", flush=True)
    return meshes
