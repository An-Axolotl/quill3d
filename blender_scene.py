"""Build a Blender scene of a quill3d output dir (STLs + info.json colours), save .blend and a render.

blender -b -P blender_scene.py -- <out_dir> [render.png]
"""
import bpy, json, math, os, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
d = os.path.abspath(argv[0])
render_path = argv[1] if len(argv) > 1 else os.path.join(d, "blender_render.png")
info = json.load(open(os.path.join(d, "info.json")))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def srgb2lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


objs = []
for f in info["filaments"]:
    p = os.path.join(d, f["part"] + ".stl")
    if not os.path.exists(p):
        continue
    bpy.ops.wm.stl_import(filepath=p)
    o = bpy.context.selected_objects[0]
    o.name = f["part"]
    h = f["color"].lstrip("#")
    rgb = [srgb2lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)]
    m = bpy.data.materials.new(f["part"] + "_pla")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = 0.55  # matte PLA
    o.data.materials.append(m)
    for poly in o.data.polygons:
        poly.use_smooth = False
    objs.append(o)

# centre on origin
mn = Vector((min(v[0] for o in objs for v in o.bound_box), min(v[1] for o in objs for v in o.bound_box), 0))
mx = Vector((max(v[0] for o in objs for v in o.bound_box), max(v[1] for o in objs for v in o.bound_box), 0))
c = (mn + mx) / 2
for o in objs:
    o.location -= c
W, H = mx.x - mn.x, mx.y - mn.y

# low sun so the strip heights cast shadows, plus soft fill
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 4.0
sun.data.angle = math.radians(3)
sun.rotation_euler = (math.radians(55), 0, math.radians(-40))
sc.collection.objects.link(sun)
world = bpy.data.worlds.new("World"); sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35

# camera: oblique, looking down the long axis
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
cam.data.lens = 50
dist = max(W, H) * 1.55
cam.location = (0, -dist * 0.62, dist * 0.82)
cam.rotation_euler = (math.radians(37), 0, 0)
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.clip_end = 5000

sc.render.engine = "CYCLES"
sc.cycles.samples = 64
sc.cycles.use_denoising = True
try:
    sc.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dv in prefs.devices:
        dv.use = True
except Exception:
    pass
sc.render.resolution_x, sc.render.resolution_y = 1400, 1400
sc.render.filepath = render_path
sc.unit_settings.scale_length = 0.001
sc.unit_settings.length_unit = "MILLIMETERS"

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(d, "quilling_scene.blend"))
bpy.ops.render.render(write_still=True)
print("RENDERED", render_path)
