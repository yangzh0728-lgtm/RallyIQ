"""Extract N frames (1920 wide) spread over a video + per-pixel median, for court fitting.
usage: extract.py KEY VIDEO [N] [MAXSEC]"""
import sys, subprocess, json, os, numpy as np, cv2
key, vid = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 15
MAX = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
out = f"/Volumes/T7/RallyIQ_training/court_v1/frames/{key}"
os.makedirs(out, exist_ok=True)
dur = float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",vid]).decode().strip())
span = min(dur, MAX)
imgs = []
for i in range(N):
    t = span * (i + 0.5) / N
    p = f"{out}/f{i:02d}_{t:07.1f}.jpg"
    if not os.path.exists(p):
        subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","2","-ss",f"{t:.2f}","-i",vid,"-frames:v","1",
                        "-vf","scale=1920:-2","-q:v","2","-y",p], check=False)
    im = cv2.imread(p)
    if im is not None: imgs.append(im)
med = np.median(np.stack(imgs), axis=0).astype(np.uint8)
cv2.imwrite(f"{out}/median.jpg", med, [cv2.IMWRITE_JPEG_QUALITY, 95])
json.dump({"video": vid, "duration": dur, "span": span, "n": len(imgs)}, open(f"{out}/meta.json","w"))
print(key, dur, len(imgs))
