"""Render own our-human.blend variants x 8 azimuths for SlushView fine-tune.
Run inside Blender: blender -b our-human.blend --python this.py -- outdir n seed
Colour (EEVEE) + normal pass (compositor) per view, 128px, white bg.
Nipples collection hidden. Variations: pose, proportions, hair on/off+scale,
light angle/intensity, camera elevation/distance. Own Gary asset only.
"""
import bpy, sys, os, math, random, json
from mathutils import Vector

argv = sys.argv[sys.argv.index("--")+1:]
OUT, N, SEED = argv[0], int(argv[1]), int(argv[2])
os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)
scene = bpy.context.scene
scene.render.engine='CYCLES'; scene.cycles.samples=4; scene.cycles.device='CPU'; scene.cycles.use_denoising=False
scene.render.resolution_x = scene.render.resolution_y = 96
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg: bg.inputs[0].default_value = (1,1,1,1); bg.inputs[1].default_value = 1.0
# hide room floor + nipples toggle
for name in ("ROOM_Floor",):
    if name in bpy.data.objects: bpy.data.objects[name].hide_render = True
if "Nipples" in bpy.data.collections:
    bpy.data.collections["Nipples"].hide_render = True
# normal pass via compositor
vl = bpy.context.view_layer
vl.use_pass_normal = True
scene.use_nodes = True
nt = scene.node_tree; nt.nodes.clear()
rl = nt.nodes.new("CompositorNodeRLayers")
comp = nt.nodes.new("CompositorNodeComposite")
nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
# normal: map [-1,1] -> [0,1] via Map Range, to file output node (path set per render)
mr = nt.nodes.new("CompositorNodeMapRange")
mr.inputs[1].default_value = -1; mr.inputs[2].default_value = 1
mr.inputs[3].default_value = 0; mr.inputs[4].default_value = 1
fo = nt.nodes.new("CompositorNodeOutputFile")
fo.format.file_format = 'PNG'
nt.links.new(rl.outputs["Normal"], mr.inputs[0])
nt.links.new(mr.outputs[0], fo.inputs[0])

cam = bpy.data.objects["ROOM_Cam"]; scene.camera = cam
cam.data.type = 'ORTHO'; cam.data.ortho_scale = 1.95
arm = bpy.data.objects["Armature.001"]
hair = bpy.data.objects.get("Hair.001")
sun = bpy.data.objects.get("ROOM_Sun")
base_pose = {b.name: (tuple(b.rotation_quaternion), tuple(b.location), tuple(b.scale)) for b in arm.pose.bones}
def reset():
    for b in arm.pose.bones:
        q,l,s = base_pose[b.name]
        b.rotation_mode='QUATERNION'; b.rotation_quaternion=q; b.location=l; b.scale=s
    arm.scale=(1,1,1)
    if hair: hair.hide_render=False; hair.scale=(1,1,1)
def rot(bone, x=0,y=0,z=0):
    if bone not in arm.pose.bones: return
    b=arm.pose.bones[bone]; b.rotation_mode='XYZ'
    b.rotation_euler=(math.radians(x),math.radians(y),math.radians(z))
manifest=[]
for i in range(N):
    reset()
    # pose variation (degrees, modest, held-out = unseen combos)
    arm_l = rng.uniform(-25,35); arm_r = rng.uniform(-25,35)
    rot("J_Bip_L_UpperArm", z=arm_l); rot("J_Bip_R_UpperArm", z=-arm_r)
    rot("J_Bip_L_LowerArm", x=rng.uniform(-30,0)); rot("J_Bip_R_LowerArm", x=rng.uniform(-30,0))
    rot("J_Bip_C_Head", x=rng.uniform(-8,8), z=rng.uniform(-12,12))
    rot("J_Bip_C_Spine", x=rng.uniform(-5,5), z=rng.uniform(-6,6))
    rot("J_Bip_L_UpperLeg", z=rng.uniform(-6,6)); rot("J_Bip_R_UpperLeg", z=rng.uniform(-6,6))
    # proportions
    arm.scale=(rng.uniform(0.92,1.08),1,rng.uniform(0.95,1.05))
    if hair:
        if rng.random()<0.15: hair.hide_render=True
        else:
            s=rng.uniform(0.9,1.15); hair.scale=(s,s,rng.uniform(0.9,1.2))
    if sun:
        sun.rotation_euler=(math.radians(rng.uniform(30,70)),0,math.radians(rng.uniform(-60,60)))
        sun.data.energy=rng.uniform(0.7,1.4)
    elev=rng.uniform(-0.05,0.25); dist=4.5; ortho=rng.uniform(1.85,2.05)
    cam.data.ortho_scale=ortho
    target=Vector((0,0,0.88))
    for az in range(0,360,45):
        a=math.radians(az)
        cam.location=target+Vector((dist*math.sin(a),-dist*math.cos(a),dist*elev))
        direction=target-cam.location
        cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=os.path.join(OUT,f"{i:04d}_az{az:03d}.png")
        fo.base_path=OUT; fo.file_slots[0].path=f"{i:04d}_az{az:03d}_normal"
        bpy.ops.render.render(write_still=True)
    manifest.append({"i":i,"arm_l":arm_l,"arm_r":arm_r,"elev":elev,"ortho":ortho})
    if i%20==0: print("variant",i,flush=True)
json.dump(manifest,open(os.path.join(OUT,"manifest.json"),"w"))
print("DONE",N)
