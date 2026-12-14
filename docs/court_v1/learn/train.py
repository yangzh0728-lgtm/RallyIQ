"""Court keypoint heatmap model (small UNet), leave-hall-group-out. usage: train.py FOLD(0-3|all) [EPOCHS]"""
import json, os, sys, math, random, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser("~/Desktop/RallyIQ/court_v1/scripts"))
import courteval as ce
torch.set_num_threads(4)
OUT = "/Volumes/T7/RallyIQ_training/court_v1/learn"
S = json.load(open(f"{OUT}/samples.json"))
S = [s for s in S if s["key"] != "0302_07"]  # disputed hand label
FOLDS = [["fairmont", "toby", "0529"], ["diamondbar", "wilson0420", "eric"], ["walnut0324", "rowland", "0906"], ["wilson0319", "walnut0320", "practice"]]
TY = [0.0, 0.76, 4.72, 8.68, 12.64, 13.4]; LX = [0.0, 0.46, 3.05, 5.64, 6.1]
KP = [(x, y) for y in TY for x in LX if not (x == 3.05 and y in (0.76, 12.64) and False)]
KP = [(x, y) for (x, y) in KP if not (x == 3.05 and (4.72 < y < 8.68))]
KP += [(0.0, 6.7), (6.1, 6.7)]  # net floor points (post line ends)
K = len(KP)
FLIP = [KP.index((round(6.1 - x, 2) if x not in (3.05,) else 3.05, y)) if (round(6.1 - x, 2) if x != 3.05 else 3.05, y) in KP else i for i, (x, y) in enumerate(KP)]
IW, IH, R = 512, 288, 4
SEG = [((0, y), (6.1, y)) for y in TY] + [((x, 0), (x, 13.4)) for x in LX if x != 3.05] + [((3.05, 0), (3.05, 4.72)), ((3.05, 8.68), (3.05, 13.4))]

def proj(H, p):
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:3], q[:, 2]

def targets(H, A):
    """H court->1920 image; A 3x3 image(1920)->input transform. returns heat (K,h,w), line (1,h,w)."""
    h, w = IH // R, IW // R
    M = np.diag([1 / R, 1 / R, 1]) @ A @ np.asarray(H)
    q, z = proj(M, np.array(KP))
    yy, xx = np.mgrid[0:h, 0:w]
    heat = np.zeros((K, h, w), np.float32)
    for i, ((x, y), zz) in enumerate(zip(q, z)):
        if zz > 0 and -2 <= x < w + 2 and -2 <= y < h + 2:
            heat[i] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    line = np.zeros((h, w), np.uint8)
    for a, b in SEG:
        p, zz = proj(M, np.linspace(a, b, 80))
        p = p[zz > 0]
        p = p[(np.abs(p) < 5000).all(1)]
        if len(p) > 1: cv2.polylines(line, [np.round(p * 8).astype(np.int32)], False, 255, 1, cv2.LINE_AA, shift=3)
    return heat, (line[None].astype(np.float32) / 255.0)

class DS(torch.utils.data.Dataset):
    def __init__(self, items, aug):
        self.items, self.aug = items, aug
        self.cache = {}
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        s = self.items[i]
        im = self.cache.get(s["img"])
        if im is None:
            im = cv2.resize(cv2.imread(s["img"]), (960, 540), interpolation=cv2.INTER_AREA); self.cache[s["img"]] = im
        H = np.asarray(s["H"], float)
        sc = 0.5  # 1920 -> 960
        if self.aug:
            z = random.uniform(1.0, 1.6); cw, ch = 960 / z, 540 / z
            x0, y0 = random.uniform(0, 960 - cw), random.uniform(0, 540 - ch)
            rot = random.uniform(-4, 4)
        else:
            z, cw, ch, x0, y0, rot = 1, 960, 540, 0, 0, 0
        A = np.array([[IW / cw, 0, -x0 * IW / cw], [0, IH / ch, -y0 * IH / ch], [0, 0, 1]]) @ np.diag([sc, sc, 1])
        if rot:
            Rm = np.vstack([cv2.getRotationMatrix2D((IW / 2, IH / 2), rot, 1), [0, 0, 1]]); A = Rm @ A
        flip = self.aug and random.random() < 0.5
        if flip: A = np.array([[-1, 0, IW - 1], [0, 1, 0], [0, 0, 1]]) @ A
        B = A @ np.diag([1 / sc, 1 / sc, 1])  # 960-image -> input
        x = cv2.warpPerspective(im, (A @ np.diag([1/sc, 1/sc, 1]) @ np.diag([sc, sc, 1])) @ np.diag([2, 2, 1]) @ np.diag([0.5, 0.5, 1]) if False else A @ np.diag([2.0, 2.0, 1]), (IW, IH), borderMode=cv2.BORDER_CONSTANT)
        heat, line = targets(H, A)
        if flip: heat = heat[FLIP]
        if self.aug:
            x = x.astype(np.float32) * random.uniform(0.7, 1.3) + random.uniform(-25, 25)
            x = np.clip(x, 0, 255)
        x = torch.from_numpy(np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0)
        return x, torch.from_numpy(np.ascontiguousarray(heat)), torch.from_numpy(line)

def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                    nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = [24, 48, 96, 160, 256]
        self.e = nn.ModuleList([cb(3, c[0]), cb(c[0], c[1]), cb(c[1], c[2]), cb(c[2], c[3]), cb(c[3], c[4])])
        self.u3, self.u2 = cb(c[4] + c[3], c[3]), cb(c[3] + c[2], c[2])
        self.ctx = nn.Sequential(nn.Conv2d(c[4], c[4], 3, padding=2, dilation=2), nn.ReLU(inplace=True), nn.Conv2d(c[4], c[4], 3, padding=4, dilation=4), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(c[2], K + 1, 1)
    def forward(self, x):
        f = []
        for i, m in enumerate(self.e):
            x = m(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
        x = self.ctx(f[4]) + f[4]
        x = self.u3(torch.cat([F.interpolate(x, size=f[3].shape[2:]), f[3]], 1))
        x = self.u2(torch.cat([F.interpolate(x, size=f[2].shape[2:]), f[2]], 1))
        return self.head(x)  # stride 4

def decode(out, thr=0.25):
    """out (K+1,h,w) logits -> H court->1920 or None, n points"""
    hm = torch.sigmoid(out[:K]).cpu().numpy()
    src, dst, wts = [], [], []
    for i in range(K):
        m = hm[i]; j = int(m.argmax()); v = m.flat[j]
        if v < thr: continue
        y, x = divmod(j, m.shape[1])
        # subpixel
        x0, x1 = max(0, x - 1), min(m.shape[1], x + 2); y0, y1 = max(0, y - 1), min(m.shape[0], y + 2)
        win = m[y0:y1, x0:x1]; gy, gx = np.mgrid[y0:y1, x0:x1]
        xs, ys = (win * gx).sum() / win.sum(), (win * gy).sum() / win.sum()
        src.append(KP[i]); dst.append(((xs + 0.5) * R - 0.5) * 1920 / IW); wts.append(v)
        dst[-1] = (dst[-1], ((ys + 0.5) * R - 0.5) * 1080 / IH)
    if len(src) < 4: return None, len(src)
    Hm, inl = cv2.findHomography(np.float64(src), np.float64(dst), cv2.RANSAC, 20.0)
    if Hm is None or inl.sum() < 4: return None, len(src)
    return Hm, int(inl.sum())

def main():
    fold = sys.argv[1]; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if fold == "all": tr, te = S, []
    else:
        hs = FOLDS[int(fold)]; tr = [s for s in S if s["hall"] not in hs]; te = [s for s in S if s["hall"] in hs]
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=8, shuffle=True, num_workers=0)
    steps = EP * len(dl); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    pw = torch.tensor(20.0, device=dev)
    t0 = time.time()
    for ep in range(EP):
        net.train(); tl = 0
        for x, h, l in dl:
            x, h, l = x.to(dev), h.to(dev), l.to(dev)
            o = net(x)
            loss = F.binary_cross_entropy_with_logits(o[:, :K], h, pos_weight=pw) + 0.5 * F.binary_cross_entropy_with_logits(o[:, K:], l, pos_weight=torch.tensor(5.0, device=dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        print(f"fold {fold} ep {ep} loss {tl/len(dl):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"{OUT}/net_fold{fold}.pt")
    if not te: return
    net.eval(); res = []
    ds = DS(te, False)
    with torch.no_grad():
        for i, s in enumerate(te):
            x, _, _ = ds[i]
            o = net(x[None].to(dev))[0]
            Hp, n = decode(o)
            e = ce.errors(Hp, s["H"])
            res.append({"img": s["img"], "hall": s["hall"], "key": s["key"], "n": n, **e, "H": None if Hp is None else Hp.tolist()})
    json.dump(res, open(f"{OUT}/eval_fold{fold}.json", "w"))
    ok = sum(1 for r in res if r["court_err_m"] is not None and r["court_err_m"] < 0.3)
    print(f"fold {fold}: {ok}/{len(res)} frames < 0.3 m", flush=True)

if __name__ == "__main__":
    main()
