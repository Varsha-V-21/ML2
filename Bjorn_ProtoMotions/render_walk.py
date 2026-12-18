import re, os, sys, torch, mujoco, imageio
from PIL import Image

XML = "ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml"
PRED = os.path.expanduser("~/MLII/motions/pred_normal_walk.pt")
OUT = os.path.expanduser("~/MLII/walk_arc_pretrained")

d = torch.load(PRED, map_location="cpu", weights_only=False)
print("keys:", list(d.keys()))
for k in ("gts", "grs", "dps", "motion_dt", "motion_num_frames", "length_starts"):
    if k not in d:
        sys.exit(f"missing key {k} in the prediction file, send me the keys above")
s, n = int(d["length_starts"][0]), int(d["motion_num_frames"][0])
pos = d["gts"][s:s + n, 0].numpy()                 # root position (body 0)
quat = d["grs"][s:s + n, 0].numpy()[:, [3, 0, 1, 2]]  # xyzw -> wxyz
dof = d["dps"][s:s + n].numpy()
fps = round(1 / float(d["motion_dt"][0]))
print(n, "frames at", fps, "fps")

# load the robot without its sensors (they broke loading before) and add a floor
text = open(XML).read()
# Add floor geometry required by the robot's contact definitions
text = text.replace(
    "<worldbody>",
    '<worldbody><geom name="floor" type="plane" size="0 0 0.1" pos="0 0 0"/>',
    1
)
text = re.sub(r"<sensor>.*?</sensor>", "", text, flags=re.S)
text = text.replace("<worldbody>",
    '<worldbody><geom name="render_floor" type="plane" size="30 30 0.1" rgba="0.55 0.6 0.65 1"/>'
    '<light pos="0 0 4" dir="0 0 -1"/>', 1)
tmp = os.path.join(os.path.dirname(XML), "_render_tmp.xml")
open(tmp, "w").write(text)
try:
    m = mujoco.MjModel.from_xml_path(tmp)
finally:
    os.remove(tmp)

print("nq", m.nq, "dof columns", dof.shape[1])
if m.nq != 7 + dof.shape[1]:
    sys.exit("qpos size does not match, send me this output")

data = mujoco.MjData(m)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 3.0, 135, -15
r = mujoco.Renderer(m, 480, 640)
frames = []
for i in range(n):
    data.qpos[:3] = pos[i]
    data.qpos[3:7] = quat[i]
    data.qpos[7:] = dof[i]
    mujoco.mj_forward(m, data)
    cam.lookat[:] = [pos[i][0], pos[i][1], 0.8]
    r.update_scene(data, camera=cam)
    frames.append(r.render().copy())

imageio.mimwrite(OUT + ".mp4", frames, fps=fps)
small = [Image.fromarray(f).resize((320, 240)) for f in frames[::2]]
small[0].save(OUT + ".gif", save_all=True, append_images=small[1:],
              duration=int(2000 / fps), loop=0)
imageio.imwrite(OUT + "_frame0.png", frames[0])
print("wrote", OUT + ".mp4, .gif and _frame0.png")
