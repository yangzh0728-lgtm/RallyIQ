"""fb_emb.py: FineBadminton-20K hitter-crop DINOv2 embeddings, one npz per video (resumable) -> ckpt/fb_emb/<vid>.npz.
Contact frame = hit start_frame. Hitter box from RTMO at the contact frame: 'bottom' = person with the lowest feet in the lower
part of the image, 'top' = largest person whose feet are above the bottom player's (heights > 4% of the frame). Same crop geometry
as crops.py (1.5 x box height square, centred 0.15 h above centre) at -200..+200 ms, box reused from the contact frame."""
import sys, json, glob, os
from pathlib import Path
import numpy as np, cv2, torch, timm
S1 = Path('/Volumes/T7/RallyIQ_training/strokes_s1'); FB = Path('/Volumes/T7/datasets/FineBadminton'); sys.path[:0] = [str(S1 / 'repo')]
from rallyiq.perception.players.pose import RTMOOnnx
pose = RTMOOnnx(str(Path.home() / 'RallyIQ/weights/rtmo-s_body7-640x640.onnx'), providers=['CPUExecutionProvider'])
torch.set_num_threads(3); dev = 'mps'
m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
OFFS = [-200, -133, -67, 0, 67, 133, 200]; SZ = 224
def pick(dets, side, H):
    ds = [d for d in dets if d.height > 0.04 * H]
    if not ds: return None
    bot = max(ds, key=lambda d: d.bbox[3])
    if side == 'bottom': return bot.bbox
    top = [d for d in ds if d.bbox[3] < bot.bbox[3] - 0.05 * H]
    return max(top, key=lambda d: d.height).bbox if top else None
for jf in sorted(glob.glob(str(FB / 'finebadminton-20K/0*_updated.json'))):
    R = json.load(open(jf)); vid = R[0]['video']; out = S1 / f'ckpt/fb_emb/{Path(vid).stem}.npz'
    if out.exists() or not (FB / 'videos' / vid).exists(): continue
    cap = cv2.VideoCapture(str(FB / 'videos' / vid)); fps = cap.get(cv2.CAP_PROP_FPS) or R[0]['fps']
    hits = [(h['start_frame'], (h['Foundational Actions Level'].get('hit type') or ''), (h['Foundational Actions Level'].get('subtype') or []),
             h['Foundational Actions Level'].get('hitter')) for r in R for h in r['hitting'] if isinstance(h.get('start_frame'), int)]
    hits.sort(key=lambda x: x[0]); E = np.zeros((len(hits), 7, 768), np.float16); ok = np.zeros(len(hits), bool); pos = -10**9
    for n, (f0, ht, sub, side) in enumerate(hits):
        fr = [f0 + int(round(o / 1000 * fps)) for o in OFFS]
        if fr[0] < pos or fr[0] - pos > 300: cap.set(cv2.CAP_PROP_POS_FRAMES, fr[0]); pos = fr[0]
        ims = {}
        while pos <= fr[-1]:
            g, im = cap.read(); pos += 1
            if not g: break
            if pos - 1 in fr: ims[pos - 1] = im
        if f0 not in ims: continue
        b = pick(pose._infer(ims[f0]), side, ims[f0].shape[0])
        if b is None: continue
        x0, y0, x1, y1 = b; h = y1 - y0; s = 1.5 * h; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * h
        M = np.float32([[SZ / s, 0, -(cx - s / 2) * SZ / s], [0, SZ / s, -(cy - s / 2) * SZ / s]])
        crops = np.stack([cv2.warpAffine(ims.get(f, ims[f0]), M, (SZ, SZ), flags=cv2.INTER_AREA)[:, :, ::-1] for f in fr])
        with torch.no_grad():
            x = (torch.from_numpy(crops.copy()).permute(0, 3, 1, 2).float().div(255).to(dev) - mean) / std
            t = m.forward_features(x); E[n] = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).cpu().numpy().astype(np.float16); ok[n] = True
    np.savez_compressed(out, E=E, ok=ok, frame=np.array([h[0] for h in hits]), type=np.array([h[1] for h in hits]),
                        sub=np.array(['|'.join(h[2]) for h in hits]), side=np.array([str(h[3]) for h in hits]))
    cap.release(); print(vid, len(hits), int(ok.sum()), flush=True)
print('done')
