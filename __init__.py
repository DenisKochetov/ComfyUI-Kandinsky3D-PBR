"""K3D PBR. The heavy dependencies live in a separate worker."""

import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path

import folder_paths
import numpy as np
import torch
import trimesh
from comfy import model_management
from comfy.utils import ProgressBar
from comfy_api.latest import ComfyExtension, Types, io, ui
from PIL import Image

HERE = Path(__file__).resolve().parent


CATEGORY = "3d/K3D PBR"
Mesh = io.Custom("KANDINSKY3D_MESH")
Material = io.Custom("K3D_TEXTURED_GLB")


def resolve_input(name):
    base = Path(folder_paths.get_input_directory()).resolve()
    path = (base / name).resolve()
    if (
        not path.is_relative_to(base)
        or path.suffix.lower() not in {".glb", ".ply", ".obj"}
        or not path.is_file()
    ):
        raise ValueError("Choose a GLB, PLY or OBJ inside ComfyUI/input")
    return path


class LoadMesh(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRLoadMesh",
            display_name="K3D • Load Mesh",
            category=CATEGORY,
            inputs=[
                io.String.Input(
                    "filename",
                    default="Beacon.glb",
                    tooltip="Relative to ComfyUI/input",
                )
            ],
            outputs=[Mesh.Output("mesh")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename):
        return hashlib.sha256(resolve_input(filename).read_bytes()).hexdigest()

    @classmethod
    def execute(cls, filename):
        m = trimesh.load(
            resolve_input(filename), force="mesh", process=False, skip_materials=True
        )
        if not len(m.faces) or not np.isfinite(m.vertices).all():
            raise ValueError("Invalid triangle mesh")
        return io.NodeOutput(m)


def run_worker(job, params):
    (job / "params.json").write_text(json.dumps(params))
    env = os.environ.copy()
    if env.get("K3D_PYTHONPATH"):
        env["PYTHONPATH"] = env["K3D_PYTHONPATH"]
    elif env.get("K3D_PYTHON"):
        env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("K3D_GEO", "ai-forever/Kandinsky3D-geo")
    env.setdefault("K3D_TEX", "ai-forever/Kandinsky3D-tex")
    if "PYTORCH_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [
        env.get("K3D_PYTHON", sys.executable),
        "-u",
        str(HERE / "worker.py"),
        str(job),
    ]
    bar = ProgressBar(params["steps"])
    lines = queue.Queue()
    tail = deque(maxlen=35)
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=job,
        start_new_session=os.name == "posix",
    ) as proc:

        def pump():
            for line in proc.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        try:
            while True:
                model_management.throw_exception_if_processing_interrupted()
                try:
                    line = lines.get(timeout=0.4)
                except queue.Empty:
                    continue
                if line is None:
                    break
                tail.append(line)
                print("[K3D PBR]", line, flush=True)
                if line.startswith("STEP "):
                    bar.update_absolute(int(line.split()[1]))
            if proc.wait():
                raise RuntimeError(
                    "\n".join(tail) or f"Texture worker exited with {proc.returncode}"
                )
        finally:
            if proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()


def reference(job, image, mask):
    if len(image) != 1 or len(mask) != 1 or mask.shape[1:] != image.shape[1:3]:
        raise ValueError(
            "Connect a single RGBA image and its mask (white = transparent)."
        )
    rgba = torch.cat([image[0].cpu(), 1 - mask[0].cpu()[..., None]], -1)
    if rgba[..., 3].max() <= 0:
        raise ValueError("Empty alpha channel")
    Image.fromarray(rgba.clamp(0, 1).mul(255).round().byte().numpy()).save(
        job / "image.png"
    )
    model_management.unload_all_models()
    model_management.soft_empty_cache()


class Geometry(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRGeometry",
            display_name="K3D • Generate Geometry",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("mask"),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2**53 - 1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Int.Input("coarse_steps", default=50, min=1, max=150),
                io.Int.Input("detail_steps", default=30, min=1, max=150),
                io.Int.Input("target_faces", default=100000, min=1000, max=2000000),
            ],
            outputs=[Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, image, mask, seed, coarse_steps, detail_steps, target_faces):
        with tempfile.TemporaryDirectory(prefix="k3dgeo-") as path:
            job = Path(path)
            reference(job, image, mask)
            run_worker(
                job,
                dict(
                    stage="geometry",
                    seed=seed,
                    coarse=coarse_steps,
                    detail=detail_steps,
                    steps=coarse_steps + detail_steps,
                    faces=target_faces,
                ),
            )
            return io.NodeOutput(
                trimesh.load(job / "shape.glb", force="mesh", process=False)
            )


class Texture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRTexture",
            display_name="K3D • Generate PBR",
            category=CATEGORY,
            inputs=[
                Mesh.Input("mesh"),
                io.Image.Input("image"),
                io.Mask.Input("mask"),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2**53 - 1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Int.Input("steps", default=20, min=1, max=100),
                io.Float.Input("cfg", default=2.5, min=0, max=15, step=0.1),
                io.Float.Input("material_cfg", default=1.5, min=0, max=15, step=0.1),
                io.Combo.Input("offload", options=["model", "sequential", "none"]),
            ],
            outputs=[Material.Output("material")],
        )

    @classmethod
    def execute(cls, mesh, image, mask, seed, steps, cfg, material_cfg, offload):
        with tempfile.TemporaryDirectory(prefix="k3dpbr-") as path:
            job = Path(path)
            reference(job, image, mask)
            trimesh.Trimesh(
                vertices=mesh.vertices, faces=mesh.faces, process=False
            ).export(job / "shape.glb")
            run_worker(
                job,
                dict(
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    material_cfg=material_cfg,
                    offload=offload,
                ),
            )
            return io.NodeOutput((job / "textured.glb").read_bytes())


def maps(data):
    import io as streams

    mesh = trimesh.load(
        streams.BytesIO(data), file_type="glb", force="mesh", process=False
    )
    mat = mesh.visual.material
    base = mat.baseColorTexture.convert("RGB")
    mr = mat.metallicRoughnessTexture.convert("RGB")
    return base, mr.getchannel("G"), mr.getchannel("B")


class Extract(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRExtract",
            display_name="K3D • Extract Maps",
            category=CATEGORY,
            inputs=[Material.Input("material")],
            outputs=[io.Image.Output(n) for n in ("albedo", "roughness", "metallic")],
        )

    @classmethod
    def execute(cls, material):
        return io.NodeOutput(
            *(
                torch.from_numpy(np.array(im.convert("RGB"))).float().div_(255)[None]
                for im in maps(material)
            )
        )


class Save(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="K3DPBRSave",
            display_name="K3D • Save PBR",
            category=CATEGORY,
            is_output_node=True,
            inputs=[
                Material.Input("material"),
                io.String.Input("filename_prefix", default="3d/K3D_PBR"),
                io.Boolean.Input("save_maps", default=True),
            ],
            outputs=[io.File3DGLB.Output("glb"), io.String.Output("path")],
        )

    @classmethod
    def execute(cls, material, filename_prefix, save_maps):
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        stem = f"{name}_{counter:05}_"
        path = Path(folder) / (stem + ".glb")
        if save_maps:
            for im, key in zip(maps(material), ("albedo", "roughness", "metallic")):
                im.save(Path(folder) / (stem + key + ".png"))
        path.write_bytes(material)
        saved = ui.SavedResult(path.name, subfolder, io.FolderType.output)
        return io.NodeOutput(
            Types.File3D(str(path)), str(path), ui=ui.Saved3DModels([saved])
        )


class Extension(ComfyExtension):
    async def get_node_list(self):
        from .rig_nodes import BakeRig, LoadAtlas, LoadRig

        return [Geometry, LoadMesh, Texture, Extract, Save, LoadRig, LoadAtlas, BakeRig]


async def comfy_entrypoint():
    return Extension()
