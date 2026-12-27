"""Mesures du protocole. python src/evaluer.py --brut brut --donnees donnees --predictions predictions --sortie results"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

from preparer import INSTANTS, VUES, lit
from simpson import diametres, fraction, volumes

CONV, GRAINES = ("propre", "commune"), (0, 1, 2)


def dice(a, b):
    s = int(a.sum()) + int(b.sum()); return 1.0 if s == 0 else float(2 * int((a & b).sum()) / s)


def ic(d):
    d = np.asarray(d, float); b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def accord(m, r):
    d = np.asarray(m) - np.asarray(r); return {"erreur_absolue": float(np.abs(d).mean()), "biais": float(d.mean()), "ecart_type": float(d.std(ddof=1)), "limites_95": [float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))], "r": float(np.corrcoef(m, r)[0, 1])}


classe = lambda fe: np.digitize(fe, [40, 50])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--brut", default="brut"); ap.add_argument("--donnees", default="donnees"); ap.add_argument("--predictions", default="predictions"); ap.add_argument("--sortie", default="results"); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    info = json.load(open(f"{a.donnees}/index.json")); N = sorted(info); env = json.load(open(f"{a.predictions}/environnement.json")); json.dump(env, open(f"{a.sortie}/environnement.json", "w"), indent=1)
    Z = {(g, k): np.load(f"{a.predictions}/g{g}_p{k}.npz") for g in GRAINES for k in range(5)}; P = {}
    for p in N:
        ref = {(v, t): lit(f"{a.brut}/database_nifti/{p}/{p}_{v}_{t}_gt.nii.gz") for v in VUES for t in INSTANTS}; V = volumes({k: diametres(*ref[k]) for k in ref})
        q = P[p] = {"pli": info[p]["pli"], "qualite": info[p]["qualite"], "fe_fournie": info[p]["fe_fournie"], "expert": {**{f"fe_{c}": fraction(V[c]) for c in CONV}, "vtd": V["propre"]["ED"], "vts": V["propre"]["ES"]}, "modele": {}}
        for g in GRAINES:
            m = {k: Z[g, info[p]["pli"]][f"{p}_{k[0]}_{k[1]}"] for k in ref}; D = {k: diametres(m[k], ref[k][1]) for k in ref}; W = volumes(D)
            q["modele"][g] = {"dice": {f"{v}_{t}": [dice(m[v, t] == s, ref[v, t][0] == s) for s in (1, 2, 3)] for v, t in ref}, "sans_contact": sum(x is not None and x[2] for x in D.values()), "echec": W is None,
                              **({} if W is None else {**{f"fe_{c}": fraction(W[c]) for c in CONV}, "vtd": W["propre"]["ED"], "vts": W["propre"]["ES"]})}
    E = {c: np.array([P[p]["expert"][f"fe_{c}"] for p in N]) for c in CONV}; pli = np.array([P[p]["pli"] for p in N]); moy = {c: np.array([E[c][pli != k].mean() for k in pli]) for c in CONV}
    M = {(g, c): np.array([moy[c][i] if P[p]["modele"][g]["echec"] else P[p]["modele"][g][f"fe_{c}"] for i, p in enumerate(N)]) for g in GRAINES for c in CONV}
    err = {c: np.mean([np.abs(M[g, c] - E[c]) for g in GRAINES], 0) for c in CONV}; formule = np.abs(E["propre"] - E["commune"]); cst = np.abs(moy["propre"] - E["propre"])
    vg = {g: np.array([np.mean([x[0] for x in P[p]["modele"][g]["dice"].values()]) for p in N]) for g in GRAINES}; d = np.mean(list(vg.values()), 0); haut = d >= np.median(d); c1, c2 = ic(err["propre"] - formule), ic(err["propre"] - cst)
    centre = lambda x: np.abs(x - x.mean()); c1b = ic(np.mean([centre(M[g, "propre"] - E["propre"]) for g in GRAINES], 0) - centre(E["propre"] - E["commune"]))
    part = lambda s, k: float((err["propre"][k] > s).mean()); Q = np.array([min((P[p]["qualite"][v] for v in VUES), key=("Poor", "Medium", "Good").index) for p in N])
    R = {"patients": len(N), "echecs": {g: sum(P[p]["modele"][g]["echec"] for p in N) for g in GRAINES}, "images_sans_contact": {g: sum(P[p]["modele"][g]["sans_contact"] for p in N) for g in GRAINES},
         "verification_formule": {c: accord(E[c], [P[p]["fe_fournie"] for p in N]) for c in CONV}, "erreur_modele": {c: ic(err[c]) for c in CONV}, "ecart_formule": ic(formule), "erreur_constante": ic(cst),
         "C1": {"difference": c1, "lecture": "écart total dû à la formule supérieur à l'erreur du modèle" if c1[2] < 0 else "erreur du modèle supérieure à l'écart total dû à la formule" if c1[1] > 0 else "non conclu"}, "C1_bis_centre": {"difference": c1b}, "C2": {"difference": c2, "lecture": "gain utile" if c2[2] < -2 else "non établi"},
         "accord_modele": {c: {g: accord(M[g, c], E[c]) for g in GRAINES} for c in CONV}, "accord_formule": accord(E["commune"], E["propre"]),
         "volumes": {v: {g: accord([P[p]["modele"][g][v] for p in N if not P[p]["modele"][g]["echec"]], [P[p]["expert"][v] for p in N if not P[p]["modele"][g]["echec"]]) for g in GRAINES} for v in ("vtd", "vts")},
         "changent_de_categorie": {"formule": int((classe(E["propre"]) != classe(E["commune"])).sum()), **{f"modele_{c}": {g: int((classe(M[g, c]) != classe(E[c])).sum()) for g in GRAINES} for c in CONV}},
         "dice": {f"{n}_{s}": float(np.mean([P[p]["modele"][g]["dice"][n][i] for p in N for g in GRAINES])) for n in (f"{v}_{t}" for v in VUES for t in INSTANTS) for i, s in enumerate(("ventricule", "myocarde", "oreillette"))}, "dice_ventricule": ic(d), "dice_ventricule_par_graine": {g: float(vg[g].mean()) for g in GRAINES},
         "dice_et_fe": {"mediane_dice": float(np.median(d)), "spearman": float(spearmanr(d, err["propre"])[0]), **{f"part_erreur_plus_de_{s}": {"dice_au_dessus_de_la_mediane": part(s, haut), "en_dessous": part(s, ~haut)} for s in (5, 10)}},
         "par_qualite": {k: {"patients": int((Q == k).sum()), "dice": float(d[Q == k].mean()), "erreur_fe": float(err["propre"][Q == k].mean())} for k in ("Good", "Medium", "Poor")}}
    e0 = np.abs(M[0, "propre"] - E["propre"]); o = sorted(range(len(N)), key=lambda i: (e0[i], N[i])); of = sorted(range(len(N)), key=lambda i: (formule[i], N[i])); h0 = vg[0] >= np.median(vg[0])
    R["cas"] = {"median": N[o[round(.5 * (len(N) - 1))]], "centile_95": N[o[round(.95 * (len(N) - 1))]], "bon_dice_mauvaise_fe": N[max((i for i in range(len(N)) if h0[i]), key=lambda i: (e0[i], N[i]))], "formule": N[of[round(.5 * (len(N) - 1))]]}
    json.dump(R, open(f"{a.sortie}/resultats.json", "w"), indent=1, ensure_ascii=False); json.dump(P, open(f"{a.sortie}/par_patient.json", "w"), ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
