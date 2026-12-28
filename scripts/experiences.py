"""Mesures, figures, tableaux et nombres du rapport. Tout est régénéré ici."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from vision3d import donnees as D, geometrie as G, stereo as S

FIG, TAB = RACINE / "rapport/figures", RACINE / "rapport/tables"
SORTIES = RACINE / "sorties"
COUL = dict(sad="#257de0", bm="#f47230", sgbm="#00b894", wls="#f2a600")
NOM = dict(sad="SAD maison", bm="StereoBM", sgbm="SGBM", wls="SGBM + WLS")
ROUGE = LinearSegmentedColormap.from_list("e", ["#f3f3f3", "#ec4647", "#7a1010"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": .7, "axes.axisbelow": True,
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlesize": 10.5, "axes.titlecolor": "#191919", "lines.linewidth": 2})


def fr(x, n=1):
    return f"{x:.{n}f}".replace(".", "{,}")


def virgule(ax):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(f)
    ax.yaxis.set_major_formatter(f)


def enregistrer(fig, nom):
    fig.savefig(FIG / f"{nom}.pdf", bbox_inches="tight", dpi=200)
    fig.savefig(SORTIES / f"{nom}.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def image(ax, img, titre, **k):
    im = ax.imshow(img, **k)
    ax.set_title(titre)
    ax.axis("off")
    return im


g, d, v = D.charger_moto()
z_vrai = G.profondeur(v)
chiffres = {}
for x in (FIG, TAB, SORTIES):
    x.mkdir(parents=True, exist_ok=True)

# 1. Temps de calcul (seul, sans autre tâche en parallèle), puis qualité.
disp, mes = {}, {}
for m in S.METHODES:
    durees = []
    for _ in range(5):
        t = time.perf_counter()
        disp[m] = S.calculer(g, d, m)
        durees.append(time.perf_counter() - t)
    mes[m] = S.mesurer(disp[m], v) | {"ms": 1000 * np.median(durees)}
with open(TAB / "methodes.tex", "w", encoding="utf8") as f:
    for m, r in mes.items():
        f.write(f"{NOM[m]} & {S.FENETRE[m]} & {fr(r['densite'])} & {fr(r['mae'], 2)} & "
                f"{fr(r['bad2'])} & {fr(r['bad2_total'])} & {r['ms']:.0f}\\\\\n")
        c = dict(sad="Sad", bm="Bm", sgbm="Sgbm", wls="Wls")[m]
        chiffres |= {c + "Densite": fr(r["densite"]), c + "Mae": fr(r["mae"], 2), c + "Bad": fr(r["bad2"]),
                     c + "Total": fr(r["bad2_total"]), c + "Ms": f"{r['ms']:.0f}"}
print({m: {k: round(float(x), 2) for k, x in r.items()} for m, r in mes.items()})

# 2. Effet de la fenêtre et du bruit (calculs indépendants, donc en parallèle).
fen = {m: [w for w in (3, 5, 7, 9, 11, 13, 15, 17, 21) if w <= S.FENETRE_MAX[m] and not (m == "bm" and w < 5)]
       for m in ("sad", "bm", "sgbm")}
sigmas, graines = (0, 5, 10, 15, 20, 30), (0, 1, 2)


def bruite(img, s, graine):
    b = np.random.default_rng(graine).normal(0, s, img.shape)
    return np.clip(img + b, 0, 255).astype(np.uint8)


def tache(t):
    m, w, s, k = t
    a, b = (g, d) if s == 0 else (bruite(g, s, 2 * k), bruite(d, s, 2 * k + 1))
    return t, S.mesurer(S.calculer(a, b, m, w=w), v)["bad2_total"]


taches = [(m, w, 0, 0) for m in fen for w in fen[m]]
taches += [(m, S.FENETRE[m], s, k) for m in S.METHODES for s in sigmas for k in (graines if s else (0,))]
with ThreadPoolExecutor(6) as ex:
    res = dict(ex.map(tache, set(taches)))

fig, ax = plt.subplots(figsize=(6.4, 3.3))
for m, ws in fen.items():
    y = [res[m, w, 0, 0] for w in ws]
    ax.plot(ws, y, "o-", color=COUL[m], ms=6, mec="white")
    ax.annotate(NOM[m], (ws[-1], y[-1]), xytext=(8, dict(sad=7, bm=-7, sgbm=0)[m]), textcoords="offset points", va="center")
ax.set(xlabel="Côté de la fenêtre (pixels)", ylabel="Pixels faux ou sans réponse (%)", ylim=(0, None), xticks=range(3, 22, 2))
enregistrer(fig, "fenetre")

fig, ax = plt.subplots(figsize=(6.4, 3.3))
for m in S.METHODES:
    y = [np.mean([res[m, S.FENETRE[m], s, k] for k in (graines if s else (0,))]) for s in sigmas]
    ax.plot(sigmas, y, "o-", color=COUL[m], ms=6, mec="white", label=NOM[m])
    chiffres[dict(sad="Sad", bm="Bm", sgbm="Sgbm", wls="Wls")[m] + "Bruit"] = fr(y[sigmas.index(20)])
    print("bruit", m, np.round(y, 1))
ax.set(xlabel="Écart-type du bruit ajouté (niveaux de gris)", ylabel="Pixels faux ou sans réponse (%)", ylim=(0, 100))
ax.legend(frameon=False, ncols=2)
enregistrer(fig, "bruit")

chiffres["RapportBm"] = f"{mes['sad']['ms'] / mes['bm']['ms']:.0f}"

# 3. Images de la scène et des résultats.
fig, a = plt.subplots(1, 3, figsize=(11, 2.8), layout="constrained")
image(a[0], g, "Image gauche"); image(a[1], d, "Image droite")
im = image(a[2], z_vrai, "Profondeur mesurée par Middlebury", cmap="magma_r")
fig.colorbar(im, ax=a[2], label="mètres", shrink=.85)
enregistrer(fig, "scene")

fig, a = plt.subplots(2, 4, figsize=(12, 4.5), layout="constrained")
for i, m in enumerate(S.METHODES):
    im = image(a[0, i], disp[m], NOM[m], cmap="magma", vmin=5, vmax=62)
    e = np.where(np.isfinite(disp[m]), np.abs(disp[m] - v), np.nan)
    er = image(a[1, i], e, f"{mes[m]['bad2_total']:.1f} % faux ou vides".replace(".", ","), cmap=ROUGE, vmin=0, vmax=8)
fig.colorbar(im, ax=a[0, :], label="disparité (px)"); fig.colorbar(er, ax=a[1, :], label="erreur (px)")
enregistrer(fig, "comparaison")

plt.imsave(FIG / "anaglyphe.png", G.anaglyphe(g, d))
plt.imsave(FIG / "gauche.png", g)
cm = plt.get_cmap("magma").copy(); cm.set_bad("white")
plt.imsave(FIG / "disparite_wls.png", np.ma.masked_invalid(disp["wls"]), cmap=cm, vmin=5, vmax=62)

# 4. Pourquoi la texture compte : coût SAD le long de la recherche.
cout = S.volume_cout(g, d, 64, 11)
gr = S.gris(g).astype(np.float32)
ecart = np.sqrt(np.maximum(S.moyenne_fenetre(gr**2, 11) - S.moyenne_fenetre(gr, 11) ** 2, 0))
juste = np.abs(np.nan_to_num(disp["sad"], nan=-99) - v) < 1
zone = np.zeros_like(juste); zone[20:-20, 80:-20] = True
yt, xt = np.unravel_index(np.where(juste & zone, ecart, -1).argmax(), v.shape)
yl, xl = np.unravel_index(np.where(np.isfinite(v) & zone, ecart, 1e9).argmin(), v.shape)
fig, a = plt.subplots(1, 2, figsize=(10, 3), layout="constrained", sharey=False)
for ax, (y, x, t) in zip(a, [(yt, xt, "Zone texturée : un seul minimum net"), (yl, xl, "Zone lisse : le minimum est ambigu")]):
    ax.plot(cout[:, y, x], color=COUL["sad"])
    ax.axvline(v[y, x], color="#191919", ls="--", lw=1.2)
    ax.set(title=t, xlabel="Décalage testé (pixels)", ylabel="Coût SAD", ylim=(0, None))
    ax.annotate("vraie valeur", (v[y, x], ax.get_ylim()[1]), xytext=(5, -10), textcoords="offset points", fontsize=9, color="#666666")
enregistrer(fig, "cout")

# 5. Profondeur : courbe théorique et erreur selon la distance.
zz = np.linspace(1, 10, 200)
fB = D.FOCALE * D.BASE
fig, ax = plt.subplots(figsize=(5.6, 3))
ax.plot(zz, fB / zz, color=COUL["sad"])
ax.set(xlabel="Profondeur Z (m)", ylabel="Décalage total (pixels)", ylim=(0, None))
for z0 in (2, 8):
    p = fB / z0 - fB / (z0 + 1)
    ax.plot([z0, z0 + 1], [fB / z0, fB / (z0 + 1)], "o", color=COUL["bm"], ms=6, mec="white")
    ax.annotate(f"de {z0} à {z0+1} m :\n{p:.0f} pixels", (z0 + .5, fB / (z0 + .5)), xytext=(14, 14), textcoords="offset points", fontsize=9)
    chiffres["Pas" + {2: "Pres", 8: "Loin"}[z0]] = f"{p:.0f}"
enregistrer(fig, "courbe")

z = G.profondeur(disp["sgbm"])
ok = np.isfinite(z) & np.isfinite(z_vrai)
bornes = np.arange(2, 5.01, .5)
centres, err, bas, haut, theo = [], [], [], [], []
sig = np.median(np.abs(disp["sgbm"] - v)[ok])
for a0, b0 in zip(bornes[:-1], bornes[1:]):
    k = ok & (z_vrai >= a0) & (z_vrai < b0)
    if k.sum() < 500:
        continue
    e = 100 * np.abs(z - z_vrai)[k]
    centres.append(np.median(z_vrai[k])); err.append(np.median(e))
    bas.append(np.percentile(e, 25)); haut.append(np.percentile(e, 75))
    print("Z", a0, k.sum(), round(err[-1], 2), "disp med", round(float(np.median(np.abs(disp['sgbm'] - v)[k])), 3))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.fill_between(centres, bas, haut, color=COUL["sgbm"], alpha=.18, lw=0, label="moitié centrale des pixels")
ax.plot(centres, err, "o-", color=COUL["sgbm"], ms=6, mec="white", label="erreur médiane mesurée")
t = np.linspace(min(centres), max(centres), 50)
ax.plot(t, 100 * t**2 / fB * sig, "--", color="#191919", lw=1.3, label=f"formule, erreur de {sig:.2f} px".replace(".", ","))
ax.set(xlabel="Profondeur réelle (m)", ylabel="Erreur sur la profondeur (cm)", ylim=(0, None))
virgule(ax); ax.legend(frameon=False, loc="upper left")
enregistrer(fig, "erreur_profondeur")
ez = np.abs(z - z_vrai)[ok]
chiffres |= {"ErrDispMed": fr(sig, 2), "ErrZMed": fr(100 * np.median(ez)), "ErrZRel": fr(100 * np.median(ez / z_vrai[ok])),
             "ZMin": fr(np.nanmin(z_vrai)), "ZMax": fr(np.nanmax(z_vrai)), "ErrZPres": fr(err[0]), "ErrZLoin": fr(err[-1])}

# 6. Nuage de points.
zw = G.profondeur(disp["wls"])
pts, coul = G.nuage(zw, g)
G.ecrire_ply(SORTIES / "moto.ply", pts, coul)
chiffres["NbPoints"] = f"{len(pts):,}".replace(",", "\\,")
fig, a = plt.subplots(1, 3, figsize=(12, 3), layout="constrained")
for ax, (an, el, t) in zip(a, [(-18, 0, "Vue tournée de 18° à gauche"), (0, 0, "Vue d'origine"), (18, 12, "Vue tournée de 18° à droite, plus haute")]):
    image(ax, G.rendre(pts, coul, an, el, recul=.5), t)
enregistrer(fig, "nuage")

# 7. Stéréogramme de Julesz.
jg, jd, jv = D.stereogramme("EMSI")
jr = S.disparite_sad(jg, jd, 24, 9, coherence=False)
chiffres["Julesz"] = fr(100 * (np.abs(jr - jv)[:, 24:] <= 1).mean())
fig, a = plt.subplots(1, 3, figsize=(12, 2.4), layout="constrained")
image(a[0], jg, "Image gauche", cmap="gray"); image(a[1], jd, "Image droite", cmap="gray")
im = image(a[2], jr, "Disparité calculée", cmap="magma", vmin=0, vmax=16)
enregistrer(fig, "julesz")

# 8. Mesure d'un objet : empattement (centre des deux roues).
import json
roues = json.loads((RACINE / "data/roues.json").read_text())
A, B = roues["avant"], roues["arriere"]
vrai, est = G.distance(z_vrai, A, B), G.distance(zw, A, B)
print("empattement", vrai, est)
chiffres |= {"RouesVrai": fr(100 * vrai), "RouesEst": fr(100 * est), "RouesErr": fr(100 * abs(est - vrai))}
fig, ax = plt.subplots(figsize=(6, 4))
image(ax, g, "")
ax.plot([A[0], B[0]], [A[1], B[1]], "o-", color="#f47230", ms=9, mec="white", lw=2.5)
ax.annotate(f"{100*est:.0f} cm".replace(".", ","), ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2), xytext=(0, -20), textcoords="offset points",
            ha="center", color="white", fontsize=13, weight="bold", bbox=dict(fc="#191919", ec="none", alpha=.8, pad=4))
enregistrer(fig, "mesure")



# 9. La forme est-elle juste ? Le sol et les surfaces verticales doivent être perpendiculaires.
def normale(x0, x1, y0, y1, decalage):
    zone = np.full_like(v, np.nan)
    zone[y0:y1, x0:x1] = v[y0:y1, x0:x1]
    p, _ = G.nuage(G.profondeur(zone, decalage=decalage), g)
    alea, garde = np.random.default_rng(0), None
    for _ in range(200):      # RANSAC : plan passant par 3 points au hasard
        a, b, c = p[alea.choice(len(p), 3, False)].astype(float)
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        proche = np.abs((p - a) @ (n / np.linalg.norm(n))) < .01 * np.median(p[:, 2])
        if garde is None or proche.sum() > garde.sum():
            garde = proche
    q = p[garde] - p[garde].mean(0)
    return np.linalg.svd(q.astype(float), full_matrices=False)[2][2]


for nom, dec in (("", D.DECALAGE), ("Sans", 0.0)):
    sol = normale(60, 300, 420, 495, dec)
    for objet, zone in (("Porte", (185, 290, 10, 85)), ("Carton", (620, 680, 190, 270))):
        angle = np.degrees(np.arccos(abs(sol @ normale(*zone, dec))))
        chiffres[f"Angle{objet}{nom}"] = fr(angle)
        print("angle", objet, nom, round(angle, 1))

with open(RACINE / "rapport/chiffres.tex", "w", encoding="utf8") as f:
    f.write("% Généré par scripts/experiences.py\n")
    for k, x in chiffres.items():
        f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
print(len(chiffres), "nombres écrits")
