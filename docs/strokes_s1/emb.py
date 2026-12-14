"""emb.py MODEL CROPDIR OUT.npz: frozen backbone embeddings of hitter crops (7 frames per row).
MODEL: a timm name (default vit_small_patch14_dinov2.lvd142m). Output E[row, frame, 2*D] = [CLS, mean patch], ok mask."""
import sys, os, glob
from pathlib import Path
import numpy as np, torch, timm
name = sys.argv[1] if len(sys.argv) > 1 else 'vit_small_patch14_dinov2.lvd142m'
cdir = Path(sys.argv[2]); out = Path(sys.argv[3])
torch.set_num_threads(4)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
m = timm.create_model(name, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
cfg = timm.data.resolve_data_config({}, model=m); mean = torch.tensor(cfg['mean']).view(1, 3, 1, 1).to(dev); std = torch.tensor(cfg['std']).view(1, 3, 1, 1).to(dev)
files = sorted(glob.glob(str(cdir / '*.npz')), key=lambda p: int(Path(p).stem)); n = int(Path(files[-1]).stem) + 1
E = None; OK = np.zeros((n, 7), bool)
with torch.no_grad():
    for f in files:
        i = int(Path(f).stem); d = np.load(f); ims = d['ims']
        x = torch.from_numpy(ims).permute(0, 3, 1, 2).float().div(255).to(dev); x = (x - mean) / std
        t = m.forward_features(x)  # (7, 1+R+P, D)
        npref = getattr(m, 'num_prefix_tokens', 1)
        v = torch.cat([t[:, 0], t[:, npref:].mean(1)], 1).cpu().numpy()
        if E is None: E = np.zeros((n, 7, v.shape[1]), np.float32)
        E[i] = v; OK[i] = d['ok']
np.savez_compressed(out, E=E, ok=OK, model=name); print('wrote', out, E.shape)
