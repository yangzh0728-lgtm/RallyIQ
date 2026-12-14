"""Collect existing trusted courts as hidden ground truth (1920x1080 image_from_court) for evaluation.
Written to /Volumes/T7/RallyIQ_training/court_v1/gt_hidden/<key>.json (NOT inside frames/ so labelling agents stay blind)."""
import json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
OUT = "/Volumes/T7/RallyIQ_training/court_v1/gt_hidden"
REPO = os.path.expanduser("~/Desktop/RallyIQ/court_v1/repo")
sys.path.insert(0, REPO)
from rallyiq.perception.calibration import court_model as cm
KP = {k.name: k.xy for k in cm.keypoints()}
S = np.diag([0.5, 0.5, 1.0])

def save(key, H, src, note=""):
    H = np.asarray(H, float); H = H / H[2, 2]
    json.dump({"key": key, "image_size": [1920, 1080], "image_from_court": H.tolist(), "source": src, "note": note},
              open(f"{OUT}/{key}.json", "w"), indent=1)
    print(key, src)

def from_points(path):
    d = json.load(open(path))
    names = [n for n in d if n in KP]
    c = np.array([KP[n] for n in names]); p = np.array([d[n] for n in names], float)
    H, _ = cv2.findHomography(c, p, 0)
    r = np.linalg.norm(cv2.perspectiveTransform(c[None].astype(np.float64), H)[0] - p, axis=1)
    return H, f"{len(names)} named points, fit median {np.median(r):.1f}px"

hs = {"0302_07": "hs0302_07", "0310_01": "hs0310_01", "0319_0233": "hs0319_0233", "0320_0239": "hs0320_0239", "0324_0245": "hs0324_0245"}
for key, name in hs.items():
    d = json.load(open(f"{REPO}/evaluation/own_courts/{name}.json"))
    fr = [f for f, v in d["frames"].items() if v.get("source", "").startswith("annot") or "propagated" not in v.get("source", "")]
    f = fr[0] if fr else sorted(d["frames"], key=int)[len(d["frames"]) // 2]
    save(key, S @ np.array(d["frames"][f]["image_from_court"]), f"evaluation/own_courts/{name}.json frame {f} (3840 -> 1920)",
         "0324_0245: valid only for the first ~55 s (camera moves)" if key == "0324_0245" else "")
TV = os.path.expanduser("~/Desktop/RallyIQ/train_v11/courts/courts")
for key, fn in {"e7695": "own_20250820_7695.json", "e7696": "own_20250820_7696.json", "e7697": "own_20250820_7697.json",
                "e7698": "own_20250820_7698.json", "0302_06": "own_20260302_06_court.json",
                "0310_03": "own_20260310_03.json", "0310_06": "own_20260310_06.json"}.items():
    d = json.load(open(f"{TV}/{fn}"))
    assert d["image_size"] == [1920, 1080]
    f = sorted(d["frames"], key=int)[len(d["frames"]) // 2]
    save(key, d["frames"][f]["image_from_court"], f"train_v11/courts/courts/{fn} frame {f}")
H, n = from_points(f"{TV}/own_20260906_0623_court_points.json"); save("0906_0623", H, "train_v11 0623 points; " + n)
H, n = from_points(os.path.expanduser("~/Desktop/RallyIQ/own_courts/cam_0529_a_court_points.json"))
for k in ["0529_0003", "0529_0004", "0529_0005", "0529_0006", "0529_0007", "0529_0008"]:
    save(k, H, "own_courts/cam_0529_a_court_points.json; " + n)
d = json.load(open(f"{REPO}/evaluation/own_courts/dji0009_calibration.json"))
save("0529_0009", d["image_from_court"], "evaluation/own_courts/dji0009_calibration.json")
H, n = from_points(os.path.expanduser("~/Desktop/RallyIQ/own_courts/own_20260906_0615_court_points.json")); save("0906_0615", H, "own_courts 0615 points; " + n)
