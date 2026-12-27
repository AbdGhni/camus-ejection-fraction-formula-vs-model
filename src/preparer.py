"""Télécharge CAMUS (images ED et ES, contours), prépare les entrées 256 x 256 et les plis.

python src/preparer.py --brut brut --sortie donnees
"""
import argparse
import glob
import json
import os
import re

import nibabel as nib
import numpy as np
from PIL import Image

DEPOT, REVISION, COTE = "miyuki17/CAMUS_public", "488258e999a75b6a8dc4bc7b24f3d271a6fd758b", 256
VUES, INSTANTS = ("2CH", "4CH"), ("ED", "ES")


def lit(f):
    n = nib.load(f)
    return np.asarray(n.dataobj).squeeze().astype(np.uint8), [float(z) for z in n.header.get_zooms()[:2]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--brut", default="brut"); ap.add_argument("--sortie", default="donnees"); a = ap.parse_args()
    if len(glob.glob(f"{a.brut}/database_nifti/*/*_E[DS]*.nii.gz")) < 4000 or len(glob.glob(f"{a.brut}/database_nifti/*/Info_*.cfg")) < 1000:
        from huggingface_hub import snapshot_download
        snapshot_download(DEPOT, repo_type="dataset", revision=REVISION, local_dir=a.brut, allow_patterns=["database_nifti/*/*_E[DS]*.nii.gz", "database_nifti/*/Info_*.cfg"])
    os.makedirs(a.sortie, exist_ok=True); X, Y, info = [], [], {}
    for i in range(1, 501):
        p = f"patient{i:04d}"; d = f"{a.brut}/database_nifti/{p}"; c = {v: dict(re.findall(r"(\w+): (\S+)", open(f"{d}/Info_{v}.cfg").read())) for v in VUES}
        info[p] = {"fe_fournie": float(c["2CH"]["EF"]), "qualite": {v: c[v]["ImageQuality"] for v in VUES}, "images": {}}
        for v in VUES:
            for t in INSTANTS:
                x, pas = lit(f"{d}/{p}_{v}_{t}.nii.gz"); y, pas_y = lit(f"{d}/{p}_{v}_{t}_gt.nii.gz"); assert x.shape == y.shape and np.allclose(pas, pas_y) and y.max() <= 3
                info[p]["images"][f"{v}_{t}"] = {"rang": len(X), "forme": list(x.shape), "pas": pas}
                X.append(np.asarray(Image.fromarray(x).resize((COTE, COTE), Image.BILINEAR))); Y.append(np.asarray(Image.fromarray(y).resize((COTE, COTE), Image.NEAREST)))
    rng = np.random.default_rng(0); tri = sorted(info, key=lambda p: (info[p]["fe_fournie"], p))
    for b in range(0, 500, 5):
        for p, k in zip(tri[b:b + 5], rng.permutation(5)): info[p]["pli"] = int(k)
    np.savez_compressed(f"{a.sortie}/images.npz", X=np.stack(X), Y=np.stack(Y)); json.dump(info, open(f"{a.sortie}/index.json", "w"), indent=0)
    print(len(info), "patients", len(X), "images", "| par pli", np.bincount([q["pli"] for q in info.values()]).tolist())
