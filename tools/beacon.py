"""Rebuild the two-bone sample GLB and its synthetic mirrored-UV material."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rig  # noqa: E402

OUT = ROOT / "examples"
OUT.mkdir(exist_ok=True)
doc = {
    "asset": {"version": "2.0", "generator": "K3D Beacon fixture"},
    "scene": 0,
    "scenes": [{"nodes": [0, 1]}],
    "nodes": [
        {"mesh": 0, "skin": 0, "name": "Beacon"},
        {"name": "Base", "children": [2]},
        {"name": "Tip"},
    ],
    "accessors": [],
    "bufferViews": [],
    "buffers": [{}],
}
blob = bytearray()


def add(array, kind):
    array = np.ascontiguousarray(array)
    blob.extend(bytes(-len(blob) % 4))
    view = dict(buffer=0, byteOffset=len(blob), byteLength=array.nbytes)
    doc["bufferViews"].append(view)
    blob.extend(array.tobytes())
    component = {"float32": 5126, "uint16": 5123}[str(array.dtype)]
    acc = dict(
        bufferView=len(doc["bufferViews"]) - 1,
        componentType=component,
        count=len(array),
        type=kind,
    )
    if kind in ["VEC3", "SCALAR"]:
        acc.update(
            min=array.min(axis=0).reshape(-1).tolist(),
            max=array.max(axis=0).reshape(-1).tolist(),
        )
    doc["accessors"].append(acc)
    return len(doc["accessors"]) - 1


profile = [
    (-1, 0.01),
    (-0.99, 0.32),
    (-0.96, 0.40),
    (-0.9, 0.43),
    (-0.79, 0.43),
    (-0.76, 0.405),
    (-0.72, 0.38),
    (-0.55, 0.36),
    (-0.4, 0.35),
    (-0.3, 0.34),
    (-0.2, 0.33),
    (-0.1, 0.32),
    (0, 0.31),
    (0.1, 0.30),
    (0.2, 0.29),
    (0.3, 0.28),
    (0.4, 0.27),
    (0.5, 0.26),
    (0.53, 0.31),
    (0.56, 0.32),
    (0.64, 0.32),
    (0.67, 0.28),
    (0.72, 0.28),
    (0.79, 0.27),
    (0.87, 0.24),
    (0.93, 0.19),
    (0.98, 0.12),
    (1, 0.01),
]
n = 48
v = []
uv = []
faces = []
for j, (y, r) in enumerate(profile):
    for i in range(n + 1):
        a = (i % n) * np.pi * 2 / n
        v.append([r * np.sin(a), y, -r * np.cos(a)])
        uv.append([0.02 + 0.96 * i / n, 0.02 + 0.96 * (1 - y) / 2])
        if i < n and j:
            k = (j - 1) * (n + 1) + i
            faces.extend([k, k + n + 1, k + 1, k + 1, k + n + 1, k + n + 2])
v = np.array(v, "f")
uv = np.array(uv, "f")
w = np.clip((v[:, 1] + 0.35) / 0.7, 0, 1)
attr = {
    "POSITION": add(v, "VEC3"),
    "TEXCOORD_0": add(uv, "VEC2"),
    "JOINTS_0": add(np.tile(np.array([0, 1, 0, 0], "uint16"), (len(v), 1)), "VEC4"),
    "WEIGHTS_0": add(np.column_stack((1 - w, w, w * 0, w * 0)), "VEC4"),
}
prim = dict(attributes=attr, indices=add(np.array(faces, "uint16"), "SCALAR"))
doc["meshes"] = [{"name": "Beacon", "primitives": [prim]}]
doc["skins"] = [
    dict(
        joints=[1, 2],
        skeleton=1,
        inverseBindMatrices=add(
            np.tile(np.eye(4, dtype="f").reshape(1, 16), (2, 1)), "MAT4"
        ),
    )
]
t = np.linspace(0, 2, 49, dtype="f")
a = 0.39 * np.sin(np.pi * t)
doc["animations"] = [
    dict(
        name="Sway",
        samplers=[
            dict(
                input=add(t, "SCALAR"),
                output=add(
                    np.column_stack((0 * t, 0 * t, np.sin(a), np.cos(a))), "VEC4"
                ),
            )
        ],
        channels=[dict(sampler=0, target=dict(node=2, path="rotation"))],
    )
]
doc["buffers"][0]["byteLength"] = len(blob)
header = json.dumps(doc).encode()
header += b" " * (-len(header) % 4)
assert len(blob) % 4 == 0
(OUT / "Beacon.glb").write_bytes(
    struct.pack(
        "<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON"
    )
    + header
    + struct.pack("<I4s", len(blob), b"BIN\0")
    + blob
)
# Make the input atlas deliberately different from the original UVs.
prim["attributes"] = {
    "POSITION": attr["POSITION"],
    "TEXCOORD_0": add(np.column_stack((1 - uv[:, 0], uv[:, 1])), "VEC2"),
}
doc["nodes"] = [dict(mesh=0)]
doc["scenes"] = [dict(nodes=[0])]
del doc["skins"], doc["animations"]
y, x = np.mgrid[0:512, 0:512] / 512
base = np.full((512, 512, 3), [18, 137, 148], np.uint8)
base[(y < 0.23) | (y > 0.87)] = [18, 40, 62]
base[(y < 0.15)] = [247, 109, 53]
base[(abs(y - 0.217) < 0.015) | (abs(y - 0.88) < 0.013)] = [255, 183, 55]
base[(abs(y - 0.72) < 0.073) & ((x * 12 - y * 3) % 1 < 0.48)] = [249, 244, 218]
base[(abs(x - 0.5) < 0.085) & (abs(y - 0.39) < 0.075)] = [17, 44, 67]
for i in (0.45, 0.50, 0.55):
    base[((x - i) / 0.014) ** 2 + ((y - 0.39) / 0.014) ** 2 < 1] = [255, 188, 73]
mr = np.zeros_like(base)
mr[:, :, 1] = np.where(y > 0.87, 90, 155)
mr[:, :, 2] = np.where(y > 0.87, 210, 0)
(OUT / "Beacon_atlas.glb").write_bytes(
    rig.attach(doc, blob, prim, 0, [Image.fromarray(base), Image.fromarray(mr)])
)
