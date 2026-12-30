# Generation backend

The ComfyUI process handles graph execution, GLB files and UV baking. Each uncached generation launches a separate Python process. It exits after returning a GLB. This keeps model dependencies out of the UI environment and releases GPU allocations on exit. The default ComfyUI model cache may be unloaded before generation.

## Configure an existing installation

Use a working [Kandinsky3D](https://github.com/ai-forever/Kandinsky3D/tree/9e93523d15308afc4dfe6a247b8640a82958b531) Python environment with its native extensions installed. PBR also needs xatlas, OpenEXR, Blender 4.1.1 and a compatible NumPy. The pinned upstream implementation uses two-dimensional `np.cross`. NumPy 2.2.6 worked in the texture worker. Separate the worker environment from ComfyUI if package versions differ.

Set variables in the shell or service that **starts ComfyUI**. Absolute paths work independently of the worker's temporary directory.

| Variable | Purpose |
|---|---|
| `K3D_PYTHON` | Python executable with Kandinsky3D. Defaults to ComfyUI's Python. |
| `BLENDER_PATH` | Blender executable for the six conditioning views. Use an absolute path. |
| `K3D_GEO` | Geometry model directory or Hub ID. Defaults to [ai-forever/Kandinsky3D-geo](https://huggingface.co/ai-forever/Kandinsky3D-geo). |
| `K3D_TEX` | PBR model directory or Hub ID. Defaults to [ai-forever/Kandinsky3D-tex](https://huggingface.co/ai-forever/Kandinsky3D-tex). |
| `K3D_DINO` | Optional complete local DINOv3 snapshot or Hub ID. Defaults to the geometry checkpoint's selection. |
| `K3D_PYTHONPATH` | Optional worker-only import paths, separated by the OS path separator. |
| `HF_HOME` | Hugging Face model and authentication cache. |

Hub IDs trigger downloads on first use. Allow space for about 15 GB of geometry and 27 GB of texture weights, DINOv3, Blender, caches and build files. Request access to [DINOv3 ViT-H+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) and run `hf auth login` with the same cache before using image-to-mesh. Keep authentication out of workflows. Texture-only runs with a supplied mesh do not use the geometry encoder.

## Optional setup helper

Run from the plugin folder. The helper follows the [upstream venv instructions](https://github.com/ai-forever/Kandinsky3D/blob/9e93523d15308afc4dfe6a247b8640a82958b531/README.md#python-venv) and pins the upstream checkout. It needs Python 3.12 with headers, Git, a supported NVIDIA GPU (SM80 or newer), compatible drivers, CUDA 12.8 with nvcc and a supported C++ compiler. It creates a new virtual environment with Torch 2.7.1 + cu128 and builds the native extensions. It does not change ComfyUI's Torch. `--blender` also runs the upstream Blender downloader. Review the plan with `--dry-run` first.

### Linux

```bash
python3.12 tools/setup_backend.py /opt/k3d-runtime --blender --dry-run
python3.12 tools/setup_backend.py /opt/k3d-runtime --blender
export K3D_PYTHON=/opt/k3d-runtime/venv/bin/python
export BLENDER_PATH=/opt/k3d-runtime/Kandinsky3D/.local/blender/blender-4.1.1-linux-x64/blender
```

Use a writable location. Then start ComfyUI in the same environment using its own Python.

### Windows

Build from the x64 Native Tools Command Prompt for VS 2022 with the Windows SDK installed.

```bat
py -3.12 tools\setup_backend.py E:\k3d-runtime --blender --dry-run
py -3.12 tools\setup_backend.py E:\k3d-runtime --blender
set "K3D_PYTHON=E:\k3d-runtime\venv\Scripts\python.exe"
set "BLENDER_PATH=E:\k3d-runtime\Kandinsky3D\.local\blender\blender-4.1.1-windows-x64\blender.exe"
set "HF_HOME=E:\models\huggingface"
```

Use the same shell for ComfyUI or transfer these variables to its launcher. The helper was checked in dry-run mode. The GPU tests used a preinstalled Linux backend on an A40 with Torch 2.11.0+cu130. A fresh native Windows build has not been validated.

## Tuning

Start with 100,000 triangles, 50 coarse and 30 detail steps. Dense geometry can make xatlas expensive. For PBR, use 20 steps with CFG 2.5 and material CFG 1.5. `model` moves entire components, `sequential` trades speed for lower GPU memory usage, and `none` keeps the model on CUDA. Seed controls are independent for geometry and materials. Save the intermediate atlas to avoid rerunning generation when only changing UV resolution or padding.
