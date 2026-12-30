"""CPU-only end-to-end tests. No ComfyUI, CUDA, Blender or downloads."""

import copy
import io
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import rig

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples"


def texture(doc, binary, slot):
    p = doc["meshes"][0]["primitives"][0]
    info = doc["materials"][p["material"]]["pbrMetallicRoughness"][slot]
    image = doc["images"][doc["textures"][info["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    return np.asarray(
        Image.open(io.BytesIO(binary[start : start + view["byteLength"]]))
    )


class TestBake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = (DEMO / "Beacon.glb").read_bytes()
        cls.atlas = (DEMO / "Beacon_atlas.glb").read_bytes()
        cls.mesh, cls.source = rig.prepare(cls.original, 0, 0, 0, 0)
        cls.output, cls.images = rig.bake(cls.source, cls.atlas, 512, 4)

    def test_skin_motion_and_mesh_are_unchanged(self):
        old, before = rig.unpack(self.original)
        new, after = rig.unpack(self.output)
        self.assertTrue(after.startswith(before))
        self.assertEqual(len(old["skins"][0]["joints"]), 2)
        self.assertEqual(len(old["animations"]), 1)
        for k in ("nodes", "accessors", "skins", "animations", "scenes"):
            self.assertEqual(old[k], new[k])
        self.assertEqual(
            old["bufferViews"], new["bufferViews"][: len(old["bufferViews"])]
        )
        meshes = copy.deepcopy(new["meshes"])
        del meshes[0]["primitives"][0]["material"]
        self.assertEqual(old["meshes"], meshes)

    def test_both_images_are_reprojected(self):
        # The fixture mirrors U, so copying an image without baking fails.
        for i, key in enumerate(("baseColorTexture", "metallicRoughnessTexture")):
            original = texture(*rig.unpack(self.atlas), key)
            baked = texture(*rig.unpack(self.output), key)
            np.testing.assert_array_equal(baked, np.asarray(self.images[i]))
            np.testing.assert_array_equal(
                baked[14:-14, 14:-14], original[14:-14, ::-1][:, 14:-14]
            )

    def test_reordered_triangles_and_winding(self):
        tri = self.mesh.triangles
        ids = np.arange(len(tri) * 6).reshape(-1, 3, 2)
        result = rig.match_faces(tri, tri[::-1, ::-1], ids[::-1, ::-1])
        np.testing.assert_array_equal(result, ids)

    def test_mismatch(self):
        _, rotated = rig.prepare(self.original, 0, 0, 0, 90)
        with self.assertRaisesRegex(ValueError, "differs"):
            rig.bake(rotated, self.atlas, 256, 0)

    def test_missing_uv(self):
        with self.assertRaisesRegex(ValueError, "TEXCOORD_1"):
            rig.prepare(self.original, 0, 0, 1, 0)

    def test_overlap(self):
        t = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]] * 2)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            rig.raster(t, t, 128, 0)

    def test_invalid_glb(self):
        for data in (b"", self.original[:-1], self.atlas[:16]):
            with self.assertRaises(ValueError):
                rig.unpack(data)

    def test_workflows(self):
        workflows = list((ROOT / "example_workflows").glob("*.json"))
        self.assertEqual(len(workflows), 4)
        for path in workflows:
            w = json.loads(path.read_text(encoding="utf-8"))
            nodes = {n["id"]: n for n in w["nodes"]}
            self.assertEqual(len(w["nodes"]), len(nodes))
            for n in nodes.values():
                self.assertTrue(
                    n["type"].startswith("K3DPBR")
                    or n["type"]
                    in ("LoadImage", "Preview3DAdvanced", "CameraAngle", "PreviewImage")
                )
                if n["type"] in (
                    "K3DPBRLoadAtlas",
                    "K3DPBRLoadMesh",
                    "K3DPBRLoadRig",
                    "LoadImage",
                ):
                    self.assertTrue((DEMO / n["widgets_values"][0]).is_file())
            for link, src, slot, dst, target, kind in w["links"]:
                self.assertIn(link, nodes[src]["outputs"][slot]["links"])
                self.assertEqual(link, nodes[dst]["inputs"][target]["link"])
                self.assertIn(kind, nodes[dst]["inputs"][target]["type"].split(","))
