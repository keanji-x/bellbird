"""Render the fixed overhead camera once with Blender 4.3 (bpy)."""
from pathlib import Path
import bpy
from mathutils import Vector

output = Path(__file__).resolve().parents[2] / "site" / "radio"
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 384
scene.render.image_settings.file_format = "WEBP"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.quality = 96
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (.34, .34, .34)
bpy.ops.object.camera_add(location=(0,0,5))
scene.camera = bpy.context.object
scene.camera.data.type = "ORTHO"
scene.camera.data.ortho_scale = 2.04
for pos, energy, size in [((-3,4,5),440,4), ((3,-2,5),110,5)]:
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.rotation_euler = (-Vector(pos)).to_track_quat("-Z","Y").to_euler()
    lamp.data.energy = energy
    lamp.data.size = size

def disc(radius, top, bevel, color):
    bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=radius, depth=top, location=(0,0,top/2))
    part = bpy.context.object
    edge = part.modifiers.new("Round edge","BEVEL")
    edge.width = bevel
    edge.segments = 10
    edge.harden_normals = True
    part.modifiers.new("Normals","WEIGHTED_NORMAL")
    material = bpy.data.materials.new("Matte")
    material.diffuse_color = (*color, 1)
    material.roughness = .58
    part.data.materials.append(material)
    return part

disc(1, .075, .032, (.47,.45,.4))
disc(.947, .087, .012, (.12,.115,.105))
for name, color, radius in [
    ("download",(.81,.78,.716),.843),
    ("play",(.062,.127,.207),.84),
    ("dial",(.744,.714,.635),.874),
]:
    face = disc(radius,.26,.102 if name!="dial" else .067,color)
    scene.render.filepath = str(output / (name+".webp"))
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(face, do_unlink=True)
