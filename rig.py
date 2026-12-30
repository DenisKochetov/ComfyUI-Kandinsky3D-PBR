"""Transfer Kandinsky3D's atlas back to an unchanged glTF skin and animation."""

import io
import json
import struct
from copy import deepcopy

import numpy as np
import trimesh
from PIL import Image


def unpack(data):
    if len(data) < 28 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Requires a binary glTF 2.0 file")
    n, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON" or 28 + n > len(data):
        raise ValueError("Invalid glTF JSON")
    doc = json.loads(data[20 : 20 + n])
    size, kind = struct.unpack_from("<I4s", data, 20 + n)
    if kind != b"BIN\0" or 28 + n + size != len(data):
        raise ValueError("Expected a single embedded GLB buffer")
    if (
        len(doc["buffers"]) != 1
        or "uri" in doc["buffers"][0]
        or any("uri" in im for im in doc.get("images", []))
    ):
        raise ValueError("Use a self-contained GLB without external files")
    if any(
        x in doc.get("extensionsUsed", [])
        for x in ("KHR_draco_mesh_compression", "EXT_meshopt_compression")
    ):
        raise ValueError("Export without Draco or meshopt compression")
    return doc, data[28 + n :]


def read(doc, binary, index):
    acc = doc["accessors"][index]
    if "sparse" in acc:
        raise ValueError("Sparse geometry accessors are unsupported")
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(
        {5126: "<f4", 5123: "<u2", 5121: "u1", 5125: "<u4"}[acc["componentType"]]
    )
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    array = np.ndarray(
        (acc["count"], width),
        dtype,
        buffer=binary,
        offset=offset,
        strides=(stride, dtype.itemsize),
    )
    if acc.get("normalized", False):
        return array.astype(np.float32) / np.iinfo(dtype).max
    return array


def geometry(doc, binary, primitive, channel=0):
    if primitive.get("mode", 4) != 4:
        raise ValueError("Select a triangle primitive")
    attr = primitive["attributes"]
    key = f"TEXCOORD_{channel}"
    if key not in attr:
        raise ValueError(f"Missing {key} on selected primitive")
    pos = read(doc, binary, attr["POSITION"]).astype(np.float32)
    uv = read(doc, binary, attr[key]).astype(np.float64)
    indices = (
        read(doc, binary, primitive["indices"]).ravel()
        if "indices" in primitive
        else np.arange(len(pos))
    )
    if (
        not len(indices)
        or indices.max() >= len(pos)
        or len(uv) != len(pos)
        or not np.isfinite(pos).all()
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Invalid position, index or UV data")
    return pos, indices.reshape(-1, 3).astype(np.int64), uv


def prepare(data, mesh_index, primitive_index, uv_set, yaw):
    doc, binary = unpack(data)
    prim = doc["meshes"][mesh_index]["primitives"][primitive_index]
    pos, faces, uv = geometry(doc, binary, prim, uv_set)
    if uv.min() < -1e-5 or uv.max() > 1.00001:
        raise ValueError(
            "The selected UV set uses multiple tiles or wrapping. Choose a single 0–1 atlas."
        )
    if np.min(np.ptp(uv, axis=0)) < 1e-6:
        raise ValueError("Empty UV channel")
    if yaw % 90:
        raise ValueError("Use a multiple of 90 degrees")
    for _ in range((yaw // 90) % 4):
        pos = pos[:, [2, 1, 0]].copy()
        pos[:, 2] *= -1
    mesh = trimesh.Trimesh(pos, faces, process=False)
    info = (data, mesh_index, primitive_index, uv_set, yaw)
    return mesh, info


def match_faces(dst, src, atlas):
    # Position identity matches xatlas topology even after seam splits,
    # reindexing and changes in triangle winding. Never project across limbs.
    if dst.shape != src.shape:
        raise ValueError(
            "Face count changed. Use the mesh output of the same rig node."
        )

    def keys(tris):
        a = np.asarray(tris, dtype="<f4").copy()
        a[a == 0] = 0
        return a.view("V12").reshape(-1, 3)

    a, b = keys(dst), keys(src)
    ia, ib = a.argsort(axis=1), b.argsort(axis=1)
    sa = np.take_along_axis(a, ia, axis=1).copy().view("V36").ravel()
    sb = np.take_along_axis(b, ib, axis=1).copy().view("V36").ravel()
    da, db = sa.argsort(), sb.argsort()
    if not np.array_equal(sa[da], sb[db]):
        raise ValueError(
            "Atlas geometry differs from rig. Check primitive, yaw and original GLB."
        )
    if np.any(sa[da[1:]] == sa[da[:-1]]):
        raise ValueError("Coincident triangles make the mapping ambiguous")
    result = np.empty_like(atlas)
    result[da[:, None], ia[da]] = atlas[db[:, None], ib[db]]
    return result


def raster(dst, src, size, padding):
    import cv2

    # glTF texture space is top-left. Evaluate the affine triangle map
    # at destination pixel centers, then sample the two source images once.
    coords = np.zeros((size, size, 2), np.float32)
    covered = np.zeros((size, size), np.uint8)
    collisions = 0
    degenerate = 0
    for tri, target in zip(dst * size - 0.5, src):
        x0, y0 = tri[0]
        (ax, ay), (bx, by) = tri[1:] - tri[0]
        area = ax * by - ay * bx
        if abs(area) < 1e-10:
            degenerate += 1
            continue
        left, t = np.maximum(np.ceil(tri.min(0)).astype(int), 0)
        r, b = np.minimum(np.floor(tri.max(0)).astype(int) + 1, size)
        if left >= r or t >= b:
            continue
        x = np.arange(left, r) - x0
        for start in range(t, b, 128):
            end = min(start + 128, b)
            y = np.arange(start, end)[:, None] - y0
            u = (x * by - y * bx) / area
            v = (ax * y - ay * x) / area
            inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
            region = covered[start:end, left:r]
            collisions += int(
                ((region > 0) & (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6)).sum()
            )
            use = inside & (region == 0)
            coords[start:end, left:r][use] = (
                target[0]
                + u[use, None] * (target[1] - target[0])
                + v[use, None] * (target[2] - target[0])
            )
            region[use] = 1
    used = int(covered.sum())
    if not used:
        raise ValueError("UV atlas has no rasterizable triangles")
    if collisions > max(16, used * 0.001):
        raise ValueError(
            f"Overlapping UV islands ({collisions} duplicate samples). Use a unique UV set."
        )
    if padding:
        dist, labels = cv2.distanceTransformWithLabels(
            1 - covered, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        nearest = np.zeros((int(labels.max()) + 1, 2), np.float32)
        nearest[labels[covered == 1]] = coords[covered == 1]
        pad = (dist <= padding) & (covered == 0)
        coords[pad] = nearest[labels[pad]]
    print(
        f"[K3D UV] covered {used}, collisions {collisions}, degenerate UV faces {degenerate}",
        flush=True,
    )
    return coords


def attach(doc, binary, primitive, channel, images):
    blob = bytearray(binary)

    def texture(img):
        out = io.BytesIO()
        img.save(out, format="PNG")
        data = out.getvalue()
        blob.extend(bytes(-len(blob) % 4))
        views = doc.setdefault("bufferViews", [])
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        image_list = doc.setdefault("images", [])
        image_list.append(dict(bufferView=len(views) - 1, mimeType="image/png"))
        textures = doc.setdefault("textures", [])
        textures.append(dict(source=len(image_list) - 1))
        return dict(index=len(textures) - 1, texCoord=channel)

    materials = doc.setdefault("materials", [])
    mat = deepcopy(materials[primitive["material"]]) if "material" in primitive else {}
    mat["name"] = mat.get("name", "Body") + " • K3D"
    mat["pbrMetallicRoughness"] = dict(
        baseColorTexture=texture(images[0]),
        metallicRoughnessTexture=texture(images[1]),
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    materials.append(mat)
    primitive["material"] = len(materials) - 1
    doc["buffers"][0]["byteLength"] = len(blob)
    blob.extend(bytes(-len(blob) % 4))
    header = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON"
        )
        + header
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )


def bake(rig, atlas, size=2048, padding=8):
    import cv2

    data, mi, pi, channel, _yaw = rig
    mesh, _ = prepare(*rig)
    doc, binary = unpack(data)
    prim = doc["meshes"][mi]["primitives"][pi]
    uv = read(doc, binary, prim["attributes"][f"TEXCOORD_{channel}"])
    g, buf = unpack(atlas)
    if len(g["meshes"]) != 1 or len(g["meshes"][0]["primitives"]) != 1:
        raise ValueError("Use a single K3D-generated atlas")
    p = g["meshes"][0]["primitives"][0]
    xyz, faces, tex = geometry(g, buf, p)
    src = match_faces(mesh.vertices[mesh.faces], xyz[faces], tex[faces])
    coords = raster(uv[mesh.faces].astype(np.float64), src, size, padding)
    mat = g["materials"][p["material"]]["pbrMetallicRoughness"]
    maps = []
    for key in ("baseColorTexture", "metallicRoughnessTexture"):
        image = g["images"][g["textures"][mat[key]["index"]]["source"]]
        view = g["bufferViews"][image["bufferView"]]
        off = view.get("byteOffset", 0)
        im = Image.open(io.BytesIO(buf[off : off + view["byteLength"]])).convert("RGB")
        xy = coords * np.array(im.size, dtype=np.float32) - 0.5
        result = cv2.remap(
            np.asarray(im), xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        maps.append(Image.fromarray(result))
    return attach(doc, binary, prim, channel, maps), maps
