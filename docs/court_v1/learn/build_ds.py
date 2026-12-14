"""Samples (frame path, image_from_court at 1920x1080, hall) from recovered courts + hidden GT."""
import json, os, glob
FR = "/Volumes/T7/RallyIQ_training/court_v1/frames"; CO = "/Volumes/T7/RallyIQ_training/court_v1/courts"; GT = "/Volumes/T7/RallyIQ_training/court_v1/gt_hidden"
def hall(k):
    if k.startswith("t"): return "toby"
    if k.startswith("e"): return "eric"
    if k.startswith("p"): return "practice"
    s = k[:4]
    return {"0302": "fairmont", "0227": "rowland", "0312": "rowland", "0310": "diamondbar", "0320": "walnut0320", "0324": "walnut0324",
            "0319": "wilson0319", "0420": "wilson0420", "0529": "0529", "0906": "0906"}[s]
KEYMAP = {}
for k in os.listdir(FR):
    if k.startswith("._"): continue
    KEYMAP[k] = k
samples = []
for k in sorted(KEYMAP):
    d = f"{FR}/{k}"
    segs = None
    cf = None
    for c in glob.glob(f"{CO}/*.json"):
        if os.path.basename(c).startswith("._"): continue
        j = json.load(open(c))
        if os.path.basename(j["video"]).split(".")[0] and d and json.load(open(f"{d}/meta.json"))["video"] == j["video"]:
            segs = j["segments"]; cf = c; break
    if segs is None and os.path.exists(f"{GT}/{k}.json"):
        segs = [{"start_s": 0, "end_s": 1e9, "image_from_court": json.load(open(f"{GT}/{k}.json"))["image_from_court"]}]
        if k == "0324_0245": segs[0]["end_s"] = 55
    if segs is None: continue
    for f in sorted(os.listdir(d)):
        if not (f.startswith("f") and f[1:3].isdigit() and f.endswith(".jpg")): continue
        t = float(f.split("_")[1][:-4])
        s = [s for s in segs if s["start_s"] <= t < s["end_s"]] or ([segs[-1]] if t >= segs[-1]["start_s"] else [])
        if not s: continue
        samples.append({"key": k, "hall": hall(k), "img": f"{d}/{f}", "H": s[0]["image_from_court"], "src": "court_v1" if cf else "gt"})
json.dump(samples, open("/Volumes/T7/RallyIQ_training/court_v1/learn/samples.json", "w"))
from collections import Counter
print(len(samples), Counter(x["hall"] for x in samples))
