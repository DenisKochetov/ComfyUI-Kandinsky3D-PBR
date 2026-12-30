# ComfyUI-Kandinsky3D-PBR

Generate geometry and PBR materials with [Kandinsky3D](https://github.com/ai-forever/Kandinsky3D), or texture an existing animated GLB **without rebuilding its rig or replacing its UVs**. Eight ComfyUI V3 nodes. No other custom node pack is required.

<p align="center">
  <img src="examples/munchkin-walk.webp" width="512" alt="Munchkin walks through four coat changes with a view of the same rig in motion">
</p>

**One rig, four coats.** Kandinsky3D-Tex generated a set of PBR maps for each reference image. Baking them onto Munchkin’s original UVs kept the same 161-bone rig, skin weights and walk cycle.

[Full-resolution video (MP4)](examples/munchkin-walk.mp4) · [Rig PBR workflow](example_workflows/K3D_Rig_PBR.json) · [Инструкция на русском](README.ru.md)

## Try original-UV baking first

The included [Beacon example](examples/preview.png) uses a two-bone rig and a procedural atlas to test the bake without a GPU or model download. The Munchkin character is shown in the video only.

Use a current ComfyUI with the V3 API and 3D preview support. Run these commands from its root with **its Python environment** active. The repository is private and Git must have access.

```sh
git clone https://github.com/DenisKochetov/ComfyUI-Kandinsky3D-PBR.git custom_nodes/ComfyUI-Kandinsky3D-PBR
python -m pip install -r custom_nodes/ComfyUI-Kandinsky3D-PBR/requirements.txt
```

If your environment already provides OpenCV through another wheel, keep a single working `cv2` provider. Disable the earlier experimental `ComfyUI-K3D-PBR` folder before loading this version because both register the same IDs.

1. Copy [Beacon.glb](examples/Beacon.glb), [Beacon_atlas.glb](examples/Beacon_atlas.glb) and [Beacon.png](examples/Beacon.png) to `ComfyUI/input`.
2. Restart ComfyUI and drop [K3D_Rig_Rebake.json](example_workflows/K3D_Rig_Rebake.json) onto the canvas.
3. Run the graph. Open the GLB from `output/3d` in Blender and play **Sway**. Three PNGs contain albedo, roughness and metallic. The GLB embeds albedo and a second texture with roughness in G and metallic in B.

## Choose a workflow

| Input | Workflow | Result |
|---|---|---|
| Rig + matching saved atlas | [Rig Rebake](example_workflows/K3D_Rig_Rebake.json) | Original UVs and animation, CPU only |
| Rig + RGBA reference | [Rig PBR](example_workflows/K3D_Rig_PBR.json) | Textured rig and reusable intermediate atlas |
| Static GLB, OBJ or PLY + RGBA | [Mesh to PBR](example_workflows/K3D_Mesh_to_PBR.json) | Static GLB with new UVs |
| Single RGBA reference | [Image to PBR](example_workflows/K3D_Image_to_PBR.json) | Generated static mesh and materials |

The last three workflows require the [generation backend](BACKEND.md). The standard Load Image node supplies both IMAGE and MASK. White mask pixels are transparent. Use one reference with a cutout alpha channel or a matching mask.

## Keep an existing animation

**Load Rigged GLB** reads a self-contained binary glTF 2.0 file from `input`. Pick zero-based mesh and primitive indices. The `parts` output and log list the material assignments. Pick a unique UV channel. Set yaw in 90° increments to orient the temporary rest mesh toward the reference.

**Generate PBR** unwraps that static copy, renders six views in Blender and predicts PBR textures. **Save PBR** can store that intermediate GLB for reuse. To bake again, copy the saved atlas into `input` and select it in **Load Saved Atlas**. Keep the same source, indices and yaw.

**Bake to Original UV + Save Rig** matches triangle corners by position, rasterizes the original UV islands and resamples the two maps. It appends textures and a material, then updates just the selected primitive's material index. The original binary data stays intact, including positions, indices, skin weights, inverse bind matrices, morph data and animation tracks. The optional padding extends island boundaries in pixels.

**Generate Geometry**, **Load Mesh** and **Extract Maps** cover image-to-mesh generation, static mesh import and separate map outputs. Use the rig loader for animated assets.

### Limits

- The source and atlas must describe the same triangle surface in local coordinates. Vertex splits, winding changes and triangle reordering are supported. Retopology, remeshing and transfer between unrelated characters are outside this workflow.
- Use a single non-overlapping UV tile in the 0–1 range. The overlap check samples the target resolution and tolerates small edge collisions. Mirrored islands sharing the same texels, coincident triangles, sparse geometry accessors, external resources, Draco and meshopt are unsupported.
- Each pass edits one primitive. Instances sharing that mesh share the material change. Existing vertex colors and material extensions can affect the appearance. Use opaque materials. No new normal map is generated.
- Export FBX or Blender sources to GLB first. The preserved data is what the GLB contains. Blender-only constraints and control rigs require the original scene.

## Run the checks

```sh
python -m unittest discover -s tests -v
```

The CPU tests cover an animated skin, byte preservation, mirrored-UV reprojection, reordered faces, rejected inputs and workflow wiring. [tools/beacon.py](tools/beacon.py) builds the demo assets. [tools/render.py](tools/render.py) and [tools/preview.py](tools/preview.py) render them with Blender.

This independent integration does not redistribute Kandinsky3D, model weights or Blender. Their respective licenses and access requirements apply.
