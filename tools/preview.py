"""Render a baked rig in three poses. blender -b -P tools/preview.py -- asset.glb out.png"""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

asset, output = sys.argv[sys.argv.index("--") + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 20
scene.cycles.use_denoising = True
scene.render.resolution_x = 1500
scene.render.resolution_y = 570
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (0.16, 0.2, 0.3)
scene.render.fps = 24
bpy.ops.import_scene.gltf(filepath=str(Path(asset).resolve()))
obj = next(o for o in scene.objects if o.type == "MESH")
for poly in obj.data.polygons:
    poly.use_smooth = True
for x, frame in [(-2.15, 13), (0, 1), (2.15, 37)]:
    scene.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(deps))
    o = bpy.data.objects.new("Pose", mesh)
    scene.collection.objects.link(o)
    o.location.x = x
obj.hide_render = True
bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -1.002))
plane = bpy.context.object
mat = bpy.data.materials.new("Slate")
mat.diffuse_color = (0.027, 0.043, 0.075, 1)
plane.data.materials.append(mat)
for loc, power, width in [
    ((-3, -4, 5), 700, 4),
    ((3, -3, 2), 250, 4),
    ((0, 3, 4), 900, 4),
]:
    bpy.ops.object.light_add(type="AREA", location=loc)
    o = bpy.context.object
    o.data.energy = power
    o.data.shape = "DISK"
    o.data.size = width
    o.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add(location=(0, -8, 1.65))
cam = scene.camera = bpy.context.object
cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.type = "ORTHO"
cam.data.ortho_scale = 6.95
scene.render.filepath = str(Path(output).resolve())
bpy.ops.render.render(write_still=True)
