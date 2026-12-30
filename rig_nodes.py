import hashlib
from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy_api.latest import Types, io, ui

from . import rig

Rig = io.Custom("K3D_RIG_SOURCE")
Material = io.Custom("K3D_TEXTURED_GLB")
Mesh = io.Custom("KANDINSKY3D_MESH")
CATEGORY = "3d/K3D PBR"


def source(filename):
    base = Path(folder_paths.get_input_directory()).resolve()
    path = (base / filename).resolve()
    if (
        not path.is_relative_to(base)
        or path.suffix.lower() != ".glb"
        or not path.is_file()
    ):
        raise ValueError("Use a GLB file inside ComfyUI/input")
    return path.read_bytes()


class LoadRig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRLoadRig",
            display_name="K3D • Load Rigged GLB",
            category=CATEGORY,
            inputs=[
                io.String.Input("filename", default="Beacon.glb"),
                io.Int.Input("mesh_index", default=0, min=0, max=65535),
                io.Int.Input(
                    "primitive_index",
                    default=0,
                    min=0,
                    max=65535,
                    tooltip="Zero-based primitive within the mesh. Only this part receives new textures.",
                ),
                io.Int.Input("uv_set", default=0, min=0, max=7),
                io.Int.Input(
                    "yaw",
                    default=0,
                    min=-180,
                    max=180,
                    step=90,
                    tooltip="Rotate the temporary mesh for alignment with the reference. Original rig is unchanged.",
                ),
            ],
            outputs=[Mesh.Output("mesh"), Rig.Output("rig"), io.String.Output("parts")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename, **kwargs):
        return hashlib.sha256(source(filename)).hexdigest()

    @classmethod
    def execute(cls, filename, mesh_index, primitive_index, uv_set, yaw):
        data = source(filename)
        doc, _ = rig.unpack(data)
        names = []
        for i, m in enumerate(doc["meshes"]):
            for j, p in enumerate(m["primitives"]):
                name = (
                    doc["materials"][p["material"]].get("name", "unnamed")
                    if "material" in p
                    else "unassigned"
                )
                names.append(f"{i}/{j} {m.get('name', 'mesh')} / {name}")
        print("[K3D UV]", names, flush=True)
        mesh, info = rig.prepare(data, mesh_index, primitive_index, uv_set, yaw)
        return io.NodeOutput(mesh, info, "\n".join(names))


class LoadAtlas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRLoadAtlas",
            display_name="K3D • Load Saved Atlas",
            category=CATEGORY,
            inputs=[
                io.String.Input(
                    "filename",
                    default="Beacon_atlas.glb",
                    tooltip="K3D output previously generated from the exact same primitive and yaw",
                )
            ],
            outputs=[Material.Output("material")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename):
        return hashlib.sha256(source(filename)).hexdigest()

    @classmethod
    def execute(cls, filename):
        return io.NodeOutput(source(filename))


class BakeRig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRBakeRig",
            display_name="K3D • Bake to Original UV + Save Rig",
            category=CATEGORY,
            is_output_node=True,
            inputs=[
                Rig.Input("rig_source"),
                Material.Input("material"),
                io.Int.Input("resolution", default=2048, min=256, max=4096, step=256),
                io.Int.Input("padding", default=8, min=0, max=64),
                io.String.Input("filename_prefix", default="3d/K3D_rig"),
                io.Boolean.Input("save_maps", default=True),
            ],
            outputs=[
                io.File3DGLB.Output("glb"),
                io.String.Output("path"),
                io.Image.Output("albedo"),
                io.Image.Output("roughness"),
                io.Image.Output("metallic"),
            ],
        )

    @classmethod
    def execute(
        cls, rig_source, material, resolution, padding, filename_prefix, save_maps
    ):
        data, (base, mr) = rig.bake(rig_source, material, resolution, padding)
        images = [base, mr.getchannel("G"), mr.getchannel("B")]
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        stem = f"{name}_{counter:05}_"
        path = Path(folder) / (stem + ".glb")
        if save_maps:
            for im, key in zip(images, ("albedo", "roughness", "metallic")):
                im.save(Path(folder) / (stem + key + ".png"))
        path.write_bytes(data)
        saved = ui.SavedResult(path.name, subfolder, io.FolderType.output)
        tensors = [
            torch.from_numpy(np.array(im.convert("RGB"))).float().div_(255)[None]
            for im in images
        ]
        return io.NodeOutput(
            Types.File3D(str(path)), str(path), *tensors, ui=ui.Saved3DModels([saved])
        )
