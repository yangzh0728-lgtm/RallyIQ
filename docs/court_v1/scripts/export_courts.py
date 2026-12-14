"""Export accepted Claude-fitted courts to /Volumes/T7/RallyIQ_training/court_v1/courts/<clip>.json.
Format: image_from_court (court metres -> 1920x1080 px) per time segment of the video."""
import json, os, sys
FR = "/Volumes/T7/RallyIQ_training/court_v1/frames"; OUT = "/Volumes/T7/RallyIQ_training/court_v1/courts"
CLIP = lambda k: ("own_20250720_" + k[1:]) if k.startswith("t") else ({"p0250": "own_20260321_0250"}.get(k) or ("own_20260322_" + k[1:]) if k.startswith("p") else f"own_2026{k}")
ACCEPT = sys.argv[1:]
index = []
for k in ACCEPT:
    d = f"{FR}/{k}"; v = json.load(open(f"{d}/verdict.json")); meta = json.load(open(f"{d}/meta.json"))
    if os.path.exists(f"{d}/segments.json"):
        segs = json.load(open(f"{d}/segments.json"))
        segs = [{"start_s": s["start_s"], "end_s": s["end_s"],
                 "image_from_court": json.load(open(f"{d}/{os.path.basename(s['fit'])}"))["image_from_court"]} for s in segs]
    else:
        segs = [{"start_s": 0, "end_s": meta["duration"], "image_from_court": json.load(open(f"{d}/fit_final.json"))["image_from_court"]}]
    segs[-1]["end_s"] = max(segs[-1]["end_s"], meta["duration"])
    out = {"clip": CLIP(k), "video": meta["video"], "image_size": [1920, 1080], "segments": segs,
           "verdict": v.get("verdict"), "view": v.get("view", "normal"),
           "checked_frames_up_to_s": meta["span"],
           "source": "Claude-fitted (court_v1 cfit), independently verified by a second Claude reviewer",
           "convention": "image_from_court maps court metres (x 0..6.1 across, y 0..13.4, y=0 baseline nearer the camera) to pixels of the video scaled to 1920x1080"}
    json.dump(out, open(f"{OUT}/{CLIP(k)}.json", "w"), indent=1)
    index.append((CLIP(k), v.get("verdict"), len(segs)))
    print(CLIP(k), v.get("verdict"), len(segs), "segments")
