"""Run with Blender in background mode to render the example input."""

from pathlib import Path

import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1] / "examples"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root / "Beacon_atlas.glb"))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"
scene.world = bpy.data.worlds.new("Soft studio")
scene.world.color = (0.33, 0.34, 0.37)
for loc, power, width in [
    ((-3, -4, 4), 520, 3.5),
    ((3, -2, 1), 190, 3),
    ((1, 2, 3), 460, 2),
]:
    bpy.ops.object.light_add(type="AREA", location=loc)
    obj = bpy.context.object
    obj.data.energy = power
    obj.data.shape = "DISK"
    obj.data.size = width
    obj.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add(location=(1.1, -5, 1.15))
cam = scene.camera = bpy.context.object
cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.36
scene.render.filepath = str(root / "Beacon.png")
bpy.ops.render.render(write_still=True)
