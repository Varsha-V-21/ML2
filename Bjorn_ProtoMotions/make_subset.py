import torch
src = "data/motion_for_trackers/g1_bones_seed_mini.pt"
d = torch.load(src, map_location="cpu", weights_only=False)
per_frame = ["gts", "grs", "gvs", "gavs", "dvs", "dps", "contacts"]
per_motion = ["motion_num_frames", "motion_lengths", "motion_dt", "motion_weights"]

def make_subset(indices, out):
    starts, nf = d["length_starts"], d["motion_num_frames"]
    fidx = torch.cat([torch.arange(int(starts[i]), int(starts[i]) + int(nf[i])) for i in indices])
    new = {}
    for k, v in d.items():
        if k in per_frame:
            new[k] = v[fidx].clone()
        elif k in per_motion:
            new[k] = v[indices].clone()
        elif k == "motion_files":
            new[k] = tuple(v[i] for i in indices)
        elif k != "length_starts":
            print("copying unknown key unchanged:", k); new[k] = v
    n = new["motion_num_frames"]
    new["length_starts"] = (torch.cumsum(n, 0) - n).to(d["length_starts"].dtype)
    torch.save(new, out)
    print(out, len(indices), "motions,", int(n.sum()), "frames")

make_subset([1, 8, 11, 19, 20, 25, 39, 40, 51, 52, 54], "/home/jovyan/MLII/motions/walk_all.pt")
make_subset([39], "/home/jovyan/MLII/motions/walk_arc.pt")
