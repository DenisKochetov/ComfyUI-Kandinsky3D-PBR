"""Kandinsky3D texture worker. Run in a dedicated Python environment."""

import json
import os
import sys
import time
from pathlib import Path

import torch
import trimesh
from PIL import Image


def geometry(job, params):
    from kandinsky3d import Kandinsky3DGeometryPipeline

    opts = {}
    if os.getenv("K3D_DINO"):
        opts["dino_model_id"] = os.environ["K3D_DINO"]
    pipe = Kandinsky3DGeometryPipeline.from_pretrained(
        os.environ["K3D_GEO"], torch_dtype=torch.float16, **opts
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.postprocess = dict(pipe.postprocess, n_faces=params["faces"])

    def step(pipe, index, timestep, state):
        offset = params["coarse"] if state["stage"] == "detail" else 0
        print("STEP", offset + index + 1, params["steps"], flush=True)

    result = pipe(
        Image.open(job / "image.png").convert("RGBA"),
        seed=params["seed"],
        coarse_num_inference_steps=params["coarse"],
        num_inference_steps=params["detail"],
        callback_on_step_end=step,
        remove_background=False,
    )
    result.meshes[0].export(job / "shape.glb", file_type="glb")


def main(job):
    params = json.loads((job / "params.json").read_text())
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The generation worker requires CUDA. For CPU baking, use Load Saved Atlas."
        )
    if params.get("stage") == "geometry":
        return geometry(job, params)
    from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline

    model = os.environ["K3D_TEX"]
    blender = os.environ.get("BLENDER_PATH")
    if blender and os.name == "posix":
        import shlex

        wrapper = job / "blender-clean"
        wrapper.write_text(
            "#!/bin/sh\nunset PYTHONPATH PYTHONHOME\nexec "
            + shlex.quote(blender)
            + ' --python-exit-code 1 "$@"\n'
        )
        wrapper.chmod(0o700)
        blender = str(wrapper)
    start = time.monotonic()
    mesh = trimesh.load(job / "shape.glb", force="mesh", process=False)
    image = Image.open(job / "image.png").convert("RGBA")
    print("Loading PBR", len(mesh.faces), "triangles", flush=True)
    pipe = Kandinsky3DTexturePipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    if params["offload"] == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif params["offload"] == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    def progress(iterable):
        for i, item in enumerate(iterable, 1):
            yield item
            print("STEP", i, len(iterable), flush=True)

    pipe.progress_bar = progress
    print("UV, six views and inference", flush=True)
    with torch.inference_mode():
        result = pipe(
            image,
            mesh,
            blender_path=blender,
            generator=torch.Generator(device="cuda").manual_seed(params["seed"]),
            num_inference_steps=params["steps"],
            guidance_scale=params["cfg"],
            material_guidance_scale=params["material_cfg"],
        )
    if len(result.mesh.faces) != len(mesh.faces):
        raise ValueError("Unexpected face count change")
    result.mesh.export(job / "textured.glb", file_type="glb")
    print(
        "Finished",
        round(time.monotonic() - start, 2),
        "s, peak GiB",
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
