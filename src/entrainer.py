"""Entraîne 15 réseaux (5 plis x 3 graines) et enregistre les masques prédits hors pli, à la taille d'origine.

Aucune mesure n'est calculée ici. python src/entrainer.py --donnees donnees --sortie predictions
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F


def normalise(x):
    x = x.float() / 255
    return (x - x.mean((-1, -2), keepdim=True)) / (x.std((-1, -2), keepdim=True) + 1e-6)


def augmente(x, y, g):
    n, dev = len(x), x.device; u = lambda b: (torch.rand(n, generator=g) * 2 - 1).to(dev) * b
    ang, ech = u(np.pi / 18), 1 + u(0.10); c, s = torch.cos(ang) / ech, torch.sin(ang) / ech
    th = torch.stack([torch.stack([c, -s, u(0.10)], 1), torch.stack([s, c, u(0.10)], 1)], 1)   # 0,10 = 5 % de la largeur
    gr = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, gr, padding_mode="border", align_corners=False); y = F.grid_sample(y[:, None].float(), gr, mode="nearest", padding_mode="border", align_corners=False)[:, 0].long()
    return x * (1 + u(0.15))[:, None, None, None] + u(0.15)[:, None, None, None], y


def entraine(X, Y, app, graine, epoques, dev):
    torch.manual_seed(graine); g = torch.Generator().manual_seed(graine)
    x, y = normalise(torch.from_numpy(X[app]).to(dev)[:, None]), torch.from_numpy(Y[app]).to(dev).long()
    m = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=1, classes=4).to(dev); pas = len(x) // 16
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques * pas)
    dice = smp.losses.DiceLoss("multiclass", classes=[1, 2, 3]); amp = dev == "cuda"; ech = torch.amp.GradScaler(dev, enabled=amp); m.train()
    for _ in range(epoques):
        perm = torch.randperm(len(x), generator=g).to(dev)
        for i in range(pas):
            j = perm[i * 16:(i + 1) * 16]; a, b = augmente(x[j], y[j], g)
            with torch.autocast(dev, enabled=amp): s = m(a)
            perte = dice(s.float(), b) + F.cross_entropy(s.float(), b)
            opt.zero_grad(); ech.scale(perte).backward(); ech.step(opt); ech.update(); sched.step()
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--donnees", default="donnees"); ap.add_argument("--sortie", default="predictions"); ap.add_argument("--epoques", type=int, default=30)
    ap.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--plis", type=int, nargs="+", default=list(range(5))); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; info = json.load(open(f"{a.donnees}/index.json")); z = np.load(f"{a.donnees}/images.npz"); X, Y = z["X"], z["Y"]
    env = {"carte": torch.cuda.get_device_name() if dev == "cuda" else "cpu", "torch": torch.__version__, "smp": smp.__version__, "epoques": a.epoques,
           "empreinte": hashlib.md5(open(__file__, "rb").read() + X.tobytes() + Y.tobytes() + json.dumps(info, sort_keys=True).encode()).hexdigest()}
    f = f"{a.sortie}/environnement.json"
    if os.path.exists(f): assert json.load(open(f)) == env, "environnement différent de celui des entraînements déjà faits"
    json.dump(env, open(f, "w"), indent=1)
    for graine in a.graines:
        for pli in a.plis:
            f = f"{a.sortie}/g{graine}_p{pli}.npz"
            if os.path.exists(f): continue
            t = time.time(); app = np.array([q["rang"] for p in info for q in info[p]["images"].values() if info[p]["pli"] != pli]); m = entraine(X, Y, app, graine, a.epoques, dev); out = {}
            with torch.no_grad():
                for p in info:
                    if info[p]["pli"] != pli: continue
                    I = info[p]["images"]; s = m(normalise(torch.from_numpy(X[[q["rang"] for q in I.values()]]).to(dev)[:, None])).float().softmax(1)
                    for k, (n, q) in enumerate(I.items()): out[f"{p}_{n}"] = F.interpolate(s[k:k + 1], q["forme"], mode="bilinear", align_corners=False).argmax(1)[0].to(torch.uint8).cpu().numpy()
            np.savez_compressed(f + ".tmp.npz", **out); os.replace(f + ".tmp.npz", f); print(os.path.basename(f), len(out), f"{time.time() - t:.0f} s", flush=True)
