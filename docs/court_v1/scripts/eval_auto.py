"""Baseline: production calibrate_frame on every extracted frame of the GT videos. Resumable; writes eval/auto_baseline.json."""
import json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, os.path.expanduser("~/Desktop/RallyIQ/court_v1/repo"))
sys.path.insert(0, os.path.dirname(__file__))
from rallyiq.perception.calibration import calibrate_frame
import courteval as ce
OUT = "/Volumes/T7/RallyIQ_training/court_v1/eval/auto_baseline.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
keys = sorted(k[:-5] for k in os.listdir(ce.GT) if k.endswith(".json") and not k.startswith("._"))
for key in keys:
    Hg = ce.gt(key)
    meta = json.load(open(f"{ce.FR}/{key}/meta.json"))
    for f in sorted(os.listdir(f"{ce.FR}/{key}")):
        if not (f.startswith("f") and f[1:3].isdigit() and f.endswith(".jpg")):
            continue
        t = float(f.split("_")[1][:-4])
        if key == "0324_0245" and t > 55:
            continue
        id_ = f"{key}/{f}"
        if id_ in res:
            continue
        im = cv2.imread(f"{ce.FR}/{key}/{f}")
        t0 = time.time()
        cal = calibrate_frame(im)
        H = cal.image_from_court if cal.status != "undeterminable" else None
        r = {"status": cal.status, "conf": round(float(cal.confidence), 3), "sec": round(time.time() - t0, 2),
             "H": None if H is None else np.asarray(H).tolist(), **ce.errors(H, Hg)}
        res[id_] = r
        json.dump(res, open(OUT, "w"))
        print(id_, r["status"], r["court_err_m"], flush=True)
print("DONE")
