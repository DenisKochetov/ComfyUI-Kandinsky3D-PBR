"""Opt-in setup of the pinned Kandinsky3D inference environment outside ComfyUI."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

UPSTREAM = "https://github.com/ai-forever/Kandinsky3D.git"
REV = "9e93523d15308afc4dfe6a247b8640a82958b531"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="New directory for checkout, virtualenv and optional Blender",
    )
    parser.add_argument(
        "--blender",
        action="store_true",
        help="Use the upstream Blender 4.1.1 download script",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without creating anything",
    )
    args = parser.parse_args()
    root = args.directory.expanduser().resolve()
    if not args.dry_run and sys.version_info[:2] != (3, 12):
        parser.error("Run with Python 3.12")
    if root.exists():
        parser.error(
            "Choose a new directory. Existing installations are never overwritten."
        )
    src = root / "Kandinsky3D"
    env = root / "venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def run(*cmd, cwd=root):
        print("+", subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
        if not args.dry_run:
            child = os.environ.copy()
            child.pop("PYTHONPATH", None)
            child["PATH"] = str(python.parent) + os.pathsep + child["PATH"]
            child["VIRTUAL_ENV"] = str(env)
            subprocess.run(cmd, check=True, cwd=cwd, env=child)

    print("New virtual environment:", env)
    if not args.dry_run:
        root.mkdir(parents=True)
        venv.create(env, with_pip=True)
    run("git", "clone", "--no-checkout", UPSTREAM, src)
    run("git", "checkout", "--detach", REV, cwd=src)
    run(
        python,
        "-m",
        "pip",
        "install",
        "torch==2.7.1",
        "torchvision==0.22.1",
        "--index-url",
        "https://download.pytorch.org/whl/cu128",
    )
    run(python, "-m", "pip", "install", "-r", "requirements.txt", cwd=src)
    run(python, "build_extensions.py", cwd=src)
    run(python, "benchmark_attention.py", "--save", cwd=src)
    if args.blender:
        if os.name == "nt":
            run(
                "powershell",
                "-NoProfile",
                "-File",
                "scripts/download_blender.ps1",
                cwd=src,
            )
            blender = src / ".local/blender/blender-4.1.1-windows-x64/blender.exe"
        else:
            run("bash", "scripts/download_blender.sh", cwd=src)
            blender = src / ".local/blender/blender-4.1.1-linux-x64/blender"
        print(f"BLENDER_PATH={blender}")
    print(f"K3D_PYTHON={python}")


if __name__ == "__main__":
    main()
