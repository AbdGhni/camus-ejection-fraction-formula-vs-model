"""Volume du ventricule gauche par la méthode biplane de Simpson, à partir de masques 2 et 4 cavités.

Étiquettes CAMUS : 1 ventricule gauche, 2 myocarde, 3 oreillette gauche.
"""
import numpy as np
from scipy import ndimage as ndi

DISQUES = 20


def principal(m):
    """Plus grande composante connexe, trous bouchés."""
    l, n = ndi.label(m)
    if n > 1:
        t = np.bincount(l.ravel()); t[0] = 0; m = l == t.argmax()
    return ndi.binary_fill_holes(m)


def axe(vg, og, pas):
    """Milieu de l'anneau mitral et apex, en mm. L'anneau est le contact entre ventricule et oreillette."""
    p = np.argwhere(vg) * pas
    c = np.argwhere(vg & ndi.binary_dilation(og, iterations=2)) * pas if og.any() else np.empty((0, 2))
    secours = len(c) < 5
    if secours:   # pas de contact : extrémité basse du grand axe
        q = p - p.mean(0); d = np.linalg.svd(q[:: max(1, len(q) // 2000)], full_matrices=False)[2][0]
        s = q @ d; bouts = [p[s <= np.quantile(s, .03)].mean(0), p[s >= np.quantile(s, .97)].mean(0)]
        base = max(bouts, key=lambda b: b[1])   # axe 1 = profondeur, la base est la plus profonde
    else:
        base = c.mean(0)
    return base, p[((p - base) ** 2).sum(1).argmax()], secours


def diametres(m, pas):
    """Longueur du grand axe et diamètre des DISQUES tranches perpendiculaires, en mm."""
    pas = np.asarray(pas, float); vg = principal(m == 1)
    if vg.sum() < 50:
        return None
    b, a, secours = axe(vg, m == 3, pas)
    L = float(np.linalg.norm(a - b)); u = (a - b) / L; p = np.argwhere(vg) * pas - b
    h = np.clip((p @ u) / L * DISQUES, 0, DISQUES - 1e-6).astype(int)
    aire = np.bincount(h, minlength=DISQUES) * pas.prod()      # aire de chaque tranche, donc diamètre moyen = aire / épaisseur
    return L, aire / (L / DISQUES), secours


def volumes(D):
    """Volumes en mL selon deux conventions. D[vue, instant] = retour de `diametres`, vues 2CH et 4CH, instants ED et ES.

    propre  : à chaque instant sa longueur (la plus grande des deux vues), méthode des disques usuelle.
    commune : la plus grande des quatre longueurs pour les deux instants, comme le script fourni avec CAMUS.
    """
    if any(D[k] is None for k in D):
        return None
    L = {t: max(D["2CH", t][0], D["4CH", t][0]) for t in ("ED", "ES")}
    v = lambda t, l: float(np.pi / 4 * (D["2CH", t][1] * D["4CH", t][1]).sum() * l / DISQUES / 1000)
    return {"propre": {t: v(t, L[t]) for t in L}, "commune": {t: v(t, max(L.values())) for t in L}}


def fraction(v):
    return 100 * (v["ED"] - v["ES"]) / v["ED"]
