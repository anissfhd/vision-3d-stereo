"""Études complémentaires du rapport : figures etu_*, tableaux et nombres.

Chaque partie est indépendante ; elles tournent en parallèle, sauf les temps."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from vision3d import alignement as A, donnees as D, etudes as E, geometrie as G, stereo as S

FIG, TAB = RACINE / "rapport/figures", RACINE / "rapport/tables"
BLEU, ORANGE, VERT, JAUNE, NOIR = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919"
COUL = dict(sad=BLEU, bm=ORANGE, sgbm=VERT, wls=JAUNE)
NOM = dict(sad="SAD maison", bm="StereoBM", sgbm="SGBM", wls="SGBM + WLS", chemins="Census + chemins")
ROUGE = LinearSegmentedColormap.from_list("e", ["#f3f3f3", "#ec4647", "#7a1010"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": .7, "axes.axisbelow": True,
    "axes.labelcolor": "#444444", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.titlesize": 10.5, "axes.titlecolor": NOIR, "lines.linewidth": 2})
VIRGULE = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def fr(x, n=1):
    return f"{x:.{n}f}".replace(".", "{,}")


def fig_(nom, fig):
    fig.savefig(FIG / f"etu_{nom}.pdf", bbox_inches="tight", dpi=170)
    plt.close(fig)


def table(nom, lignes):
    with open(TAB / f"etu_{nom}.tex", "w", encoding="utf8") as f:
        f.writelines(" & ".join(map(str, l)) + "\\\\\n" for l in lignes)


def image(ax, img, titre="", **k):
    im = ax.imshow(img, **k)
    ax.set_title(titre)
    ax.axis("off")
    return im


def courbes(nom, x, series, xl, yl="Pixels faux ou sans réponse (%)", taille=(6.4, 3.3), **k):
    fig, ax = plt.subplots(figsize=taille)
    for n, (y, c) in series.items():
        ax.plot(x, y, "o-", color=c, ms=6, mec="white", label=n)
    ax.set(xlabel=xl, ylabel=yl, **({"ylim": (0, None)} | k))
    if "xticklabels" not in k:
        ax.xaxis.set_major_formatter(VIRGULE)
    ax.legend(frameon=False, ncols=1 if "xticklabels" in k else 2)
    fig_(nom, fig)


g, d, v = D.charger_moto()
connu = np.isfinite(v)
total = lambda r, ref=v: S.mesurer(r, ref)["bad2_total"]
MAG = plt.get_cmap("magma").copy()
MAG.set_bad("white")


def temps():
    """À lancer seul : les durées seraient faussées par d'autres calculs."""
    def duree(f, n=3):
        t = []
        for _ in range(n):
            a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
        return 1000 * float(np.median(t))
    gr = S.gris(g).astype(np.float32)
    ws = (3, 5, 7, 9, 11, 15, 21)
    def directe(w):
        r = w // 2
        p = np.pad(gr, r, mode="edge")
        s = np.zeros_like(gr)
        for i in range(w):
            for j in range(w):
                s += p[i : i + gr.shape[0], j : j + gr.shape[1]]
        return s / w**2
    ti, tn = [duree(lambda: S.moyenne_fenetre(gr, w), 7) for w in ws], [duree(lambda: directe(w)) for w in ws]
    courbes("integrale", ws, {"addition directe": (tn, ORANGE), "image intégrale": (ti, BLEU)},
            "Côté de la fenêtre (pixels)", "Temps pour une image (ms)", xticks=ws)
    n = {"IntegraleMs": fr(np.mean(ti)), "DirecteMs": fr(tn[4]), "DirecteGrand": fr(tn[-1], 0)}
    tailles, res = (.25, .5, .75, 1, 1.5), {m: [] for m in [*S.METHODES, "chemins"]}
    for k in tailles:
        a, b = (cv2.resize(i, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for i in (g, d))
        nb = int(np.ceil(64 * k / 16) * 16)
        for m in res:
            res[m].append(duree(lambda: E.disparite_chemins(a, b, nb) if m == "chemins" else S.calculer(a, b, m, nb), 1 if m == "chemins" else 3))
    mpx = [round(k * k * g.shape[0] * g.shape[1] / 1e6, 3) for k in tailles]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for m, y in res.items():
        ax.plot(mpx, y, "o-", color=COUL.get(m, NOIR), ms=6, mec="white", label=NOM[m])
    ax.set(xscale="log", yscale="log", xlabel="Taille de l'image (millions de pixels)", ylabel="Temps de calcul (ms)", xticks=mpx)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    fig_("temps", fig)
    table("temps", [[f"${int(g.shape[1]*k)}\\times{int(g.shape[0]*k)}$", int(np.ceil(64*k/16)*16)] + [f"{res[m][i]:.0f}" for m in res] for i, k in enumerate(tailles)])
    n["CheminsMs"] = f"{res['chemins'][3]:.0f}"
    return n


def regions():
    cach = E.cachees(v)
    gr = S.gris(g).astype(np.float32)
    ecart = np.sqrt(np.maximum(S.moyenne_fenetre(gr**2, 11) - S.moyenne_fenetre(gr, 11) ** 2, 0))
    vv = np.where(connu, v, np.nanmedian(v)).astype(np.float32)
    # Bord : saut de plus de 2 px dans un voisinage 9 x 9, là où tout est connu.
    noyau = np.ones((9, 9), np.uint8)
    plein = cv2.erode(connu.astype(np.uint8), noyau) > 0
    bord = plein & (cv2.dilate(vv, noyau) - cv2.erode(vv, noyau) > 2 + 4)
    zones = {"Cachée": connu & cach}
    zones["Bord d'objet"] = connu & bord & ~cach
    zones["Lisse"] = connu & (ecart < 5) & ~bord & ~cach
    zones["Texturée"] = connu & ~(zones["Cachée"] | zones["Bord d'objet"] | zones["Lisse"])
    r = {m: S.calculer(g, d, m) for m in S.METHODES} | {"chemins": E.disparite_chemins(g, d)}
    l = []
    for n in ("Texturée", "Lisse", "Bord d'objet", "Cachée"):
        z = zones[n]
        l.append([n, fr(100 * z.sum() / connu.sum())] + [fr(100 * (1 - (np.abs(q - v)[z] <= 2).mean())) for q in r.values()])
    l.append(["\\midrule Ensemble", "100"] + [fr(total(q)) for q in r.values()])
    table("regions", l)
    carte = np.zeros(v.shape, int)
    for i, n in enumerate(("Texturée", "Lisse", "Bord d'objet", "Cachée")):
        carte[zones[n]] = i + 1
    fig, a = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    image(a[0], g, "Image gauche")
    cs = ["#ffffff", "#c9ddf5", JAUNE, VERT, "#a11d2b"]
    image(a[1], carte, "Type de zone", cmap=ListedColormap(cs), vmin=-.5, vmax=4.5, interpolation="nearest")
    a[1].legend(handles=[matplotlib.patches.Patch(fc=c, ec="#bbbbbb", label=n) for c, n in zip(cs[1:] + cs[:1], ("texturée", "lisse", "bord d'objet", "cachée", "sans référence"))],
                loc="upper center", bbox_to_anchor=(.5, -.01), ncols=5, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1)
    fig_("regions", fig)
    # Seuils d'erreur.
    s = np.linspace(.1, 6, 60)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for m, q in r.items():
        e = np.nan_to_num(np.abs(q - v)[connu], nan=1e9)
        ax.plot(s, [100 * (e <= t).mean() for t in s], color=COUL.get(m, NOIR), label=NOM[m], ls="--" if m == "chemins" else "-")
    ax.axvline(2, color="#999999", lw=1, ls=":")
    ax.set(xlabel="Erreur acceptée (pixels)", ylabel="Pixels corrects (%)", ylim=(0, 100), xlim=(0, 6))
    ax.legend(frameon=False, loc="lower right")
    fig_("seuils", fig)
    table("seuils", [[NOM[m]] + [fr(100 * (np.nan_to_num(np.abs(q - v)[connu], nan=1e9) > t).mean()) for t in (.5, 1, 2, 4)] for m, q in r.items()])
    # Cinq cartes et zones d'échec.
    fig, a = plt.subplots(3, 6, figsize=(12.5, 5.9), layout="constrained")
    for i, (n, (x0, y0)) in enumerate({"Porte lisse": (170, 5), "Roue avant": (520, 270), "Guidon et rayonnage": (440, 60)}.items()):
        c = (slice(y0, y0 + 130), slice(x0, x0 + 170))
        image(a[i, 0], g[c], n)
        image(a[i, 1], np.ma.masked_invalid(v[c]), "Référence" if not i else "", cmap=MAG, vmin=5, vmax=62)
        for j, m in enumerate(("sad", "sgbm", "wls", "chemins")):
            image(a[i, j + 2], np.ma.masked_invalid(r[m][c]), NOM[m] if not i else "", cmap=MAG, vmin=5, vmax=62)
    fig_("zooms", fig)
    # Erreur signée sous le pixel.
    brut = S.choisir(S.volume_cout(g, d, 64, 11), sous_pixel=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    b = np.linspace(-1.5, 1.5, 61)
    for n, q, c in (("SAD, entier", brut, ORANGE), ("SAD, parabole", r["sad"], BLEU), ("SGBM", r["sgbm"], VERT)):
        e = (q - v)[connu & np.isfinite(q)]
        y, _ = np.histogram(e, b)
        ax.plot((b[1:] + b[:-1]) / 2, 100 * y / len(e), color=c, label=n)
    ax.set(xlabel="Disparité calculée moins disparité vraie (pixels)", ylabel="Part des réponses (%)", ylim=(0, None))
    ax.xaxis.set_major_formatter(VIRGULE); ax.legend(frameon=False)
    fig_("souspixel", fig)
    med = lambda q: float(np.nanmedian(np.abs(q - v)))
    t = lambda q: S.mesurer(q, v)
    c = t(r["chemins"])
    return {"MedEntier": fr(med(brut), 2), "MedParabole": fr(med(r["sad"]), 2), "MedSgbm": fr(med(r["sgbm"]), 2),
            "CheminsTotal": fr(c["bad2_total"]), "CheminsMae": fr(c["mae"], 2), "CheminsDensite": fr(c["densite"]),
            "PartCachee": fr(100 * zones["Cachée"].sum() / connu.sum()), "PartLisse": fr(100 * zones["Lisse"].sum() / connu.sum())}


def couts():
    ws, coul = (3, 5, 7, 11, 15), {"SAD": BLEU, "SSD": ORANGE, "NCC": VERT, "Census": NOIR}
    r = {n: [total(S.choisir(f(g, d, 64, w))) for w in ws] for n, f in E.COUTS.items()}
    courbes("couts", ws, {n: (y, coul[n]) for n, y in r.items()}, "Côté de la fenêtre (pixels)", xticks=ws)
    table("couts", [[n] + [fr(x) for x in y] for n, y in r.items()])
    gains = (.6, .8, .9, 1, 1.1, 1.2, 1.4)
    l = {n: [total(S.choisir(f(g, np.clip(d * k, 0, 255).astype(np.uint8), 64, 11))) for k in gains] for n, f in E.COUTS.items()}
    courbes("lumiere", gains, {n: (y, coul[n]) for n, y in l.items()}, "Luminosité de l'image droite (1 = inchangée)", ylim=(0, 100))
    table("lumiere", [[n] + [fr(x) for x in y] for n, y in l.items()])
    # Codes census et chemins.
    return {"NccTotal": fr(r["NCC"][3]), "CensusTotal": fr(r["Census"][3]), "SsdTotal": fr(r["SSD"][3]),
            "SadSombre": fr(l["SAD"][1]), "CensusSombre": fr(l["Census"][1]), "NccSombre": fr(l["NCC"][1])}


def ablation():
    c = S.volume_cout(g, d, 64, 11)
    et = [("Minimum du coût seul", S.choisir(c, False, False)), ("+ parabole (sous le pixel)", S.choisir(c, True, False)),
          ("+ vérification gauche-droite", S.choisir(c))]
    et += [("+ filtre médian", E.median(et[-1][1]))]
    et += [("+ remplissage des trous", E.boucher_trous(et[-1][1]))]
    def ligne(n, q):
        m = S.mesurer(q, v)
        e = np.nan_to_num(np.abs(q - v)[connu], nan=1e9)
        return [n, fr(m["densite"]), fr(m["mae"], 2), fr(100 * (e > .5).mean()), fr(m["bad2"]), fr(m["bad2_total"])]
    table("ablation", [ligne(*x) for x in et])
    fig, a = plt.subplots(1, 3, figsize=(12, 2.9), layout="constrained")
    for ax, i, t in zip(a, (1, 2, 4), ("Minimum du coût", "Après vérification", "Après médiane et remplissage")):
        im = image(ax, np.ma.masked_invalid(et[i][1]), t, cmap=MAG, vmin=5, vmax=62)
    fig.colorbar(im, ax=a, label="disparité (px)", shrink=.85)
    fig_("ablation", fig)
    cc = E.volume_census(g, d, 64, 3)
    p = [("Census seul", S.choisir(cc))]
    for n in (4, 8):
        p.append((f"+ {n} chemins", S.choisir(E.agreger_chemins(cc, 1., 8., n))))
    p += [("+ filtre médian", E.median(p[-1][1]))]
    p += [("+ remplissage des trous", E.boucher_trous(p[-1][1]))]
    table("chemins", [ligne(*x) for x in p])
    fig, a = plt.subplots(1, 3, figsize=(12, 2.9), layout="constrained")
    for ax, i, t in zip(a, (0, 2, 4), ("Census seul", "Avec 8 chemins", "Résultat final")):
        im = image(ax, np.ma.masked_invalid(p[i][1]), t, cmap=MAG, vmin=5, vmax=62)
    fig.colorbar(im, ax=a, label="disparité (px)", shrink=.85)
    fig_("chemins", fig)
    l = []
    for p1 in (.5, 1, 2):
        l.append([fr(p1)] + [fr(total(E.boucher_trous(E.median(S.choisir(E.agreger_chemins(cc, p1, p2)))))) for p2 in (4, 8, 16, 32)])
    table("penalites", l)
    m0, m2, m4 = total(et[0][1]), total(et[4][1]), total(p[0][1])
    return {"AblBrut": fr(m0), "AblFinal": fr(m2), "CensusSeul": fr(m4), "CheminsSans": fr(total(p[2][1])), "CheminsQuatre": fr(total(p[1][1]))}


def reglages():
    n = {}
    # Pénalités de SGBM.
    def sgbm(k1, k2, w=5):
        gg, dd = S._avec_marge(g, d, 64)
        m = S._creer_sgbm(64, w); m.setP1(k1 * 3 * w * w); m.setP2(k2 * 3 * w * w)
        r = m.compute(gg, dd)[:, 64:].astype(np.float32) / 16
        r[r <= 0] = np.nan
        return r
    ks = [(0, 0), (1, 4), (2, 8), (4, 16), (8, 32), (16, 64)]
    q = [sgbm(*k) for k in ks]
    m = [S.mesurer(x, v) for x in q]
    table("sgbm", [[a, b, fr(x["densite"]), fr(x["mae"], 2), fr(x["bad2"]), fr(x["bad2_total"])] for (a, b), x in zip(ks, m)])
    fig, a = plt.subplots(1, 3, figsize=(12, 2.9), layout="constrained")
    for ax, i, t in zip(a, (0, 2, 4), ("Sans pénalité", "Pénalités faibles (2 et 8)", "Pénalités retenues (8 et 32)")):
        im = image(ax, np.ma.masked_invalid(q[i]), t, cmap=MAG, vmin=5, vmax=62)
    fig.colorbar(im, ax=a, label="disparité (px)", shrink=.85)
    fig_("sgbm", fig)
    n |= {"SgbmSans": fr(m[0]["bad2_total"])}
    # Filtre WLS.
    gg, dd = S._avec_marge(g, d, 64)
    sg = S._creer_sgbm(64, 5); sg.setUniquenessRatio(0); sg.setDisp12MaxDiff(1000000); sg.setSpeckleWindowSize(0)
    b1, b2 = sg.compute(gg, dd), cv2.ximgproc.createRightMatcher(sg).compute(dd, gg)
    l, garde = [], {}
    for lam in (100, 1000, 8000, 50000):
        x = [f"{lam:,}".replace(",", "\\,")]
        for sig in (.5, 1.0, 1.5, 3.0):
            f = cv2.ximgproc.createDisparityWLSFilter(sg); f.setLambda(lam); f.setSigmaColor(sig)
            r = f.filter(b1, gg, disparity_map_right=b2)[:, 64:].astype(np.float32) / 16
            r[(r <= 0) | (r > 64)] = np.nan
            garde[lam, sig] = r
            x.append(fr(total(r)))
        l.append(x)
    table("wls", l)
    # Désalignement vertical, puis nombre de disparités.
    dy = (0, .5, 1, 1.5, 2, 3)
    def decale(k):
        return cv2.warpAffine(d, np.float32([[1, 0, 0], [0, 1, k]]), d.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    r = {me: [total(S.calculer(g, decale(k), me)) for k in dy] for me in S.METHODES}
    courbes("alignement", dy, {NOM[me]: (y, COUL[me]) for me, y in r.items()}, "Décalage vertical entre les deux images (pixels)", ylim=(0, 100))
    n |= {"AligSgbmDemi": fr(r["sgbm"][1]), "AligSgbmDeux": fr(r["sgbm"][4]), "AligWlsDeux": fr(r["wls"][4]), "AligSadDeux": fr(r["sad"][4])}
    nbs = (16, 32, 48, 64, 80, 96, 128)
    r = {me: [total(S.calculer(g, d, me, nb)) for nb in nbs] for me in S.METHODES}
    courbes("nbdisp", nbs, {NOM[me]: (y, COUL[me]) for me, y in r.items()}, "Décalage maximal cherché (pixels)", ylim=(0, 100), xticks=nbs)
    n |= {"NbSadGrand": fr(r["sad"][-1]), "NbSgbmGrand": fr(r["sgbm"][-1]), "NbSgbmPetit": fr(r["sgbm"][1]),
          "PartTrente": fr(100 * (v[connu] > 32).mean(), 0)}
    return n


def synthese():
    a, b, dv, oc = E.scene_synthese()
    r = {m: S.calculer(a, b, m, 96) for m in S.METHODES} | {"chemins": E.disparite_chemins(a, b, 96)}
    n = {}
    fig, x = plt.subplots(1, 4, figsize=(13, 2.5), layout="constrained")
    image(x[0], a, "Image gauche"); image(x[1], b, "Image droite")
    im = image(x[2], E.F_SYN * .2 / dv, "Profondeur exacte", cmap="magma_r"); fig.colorbar(im, ax=x[2], label="m", shrink=.85)
    image(x[3], oc, "Zones cachées (en noir)", cmap="gray_r")
    fig_("synthese", fig)
    fig, x = plt.subplots(2, 5, figsize=(13, 3.7), layout="constrained")
    for i, (m, q) in enumerate(r.items()):
        im = image(x[0, i], np.ma.masked_invalid(q), NOM[m], cmap=MAG, vmin=15, vmax=75)
        er = image(x[1, i], np.abs(q - dv), "", cmap=ROUGE, vmin=0, vmax=4)
    fig.colorbar(im, ax=x[0, :], label="disparité (px)"); fig.colorbar(er, ax=x[1, :], label="erreur (px)")
    fig_("synthese_res", fig)
    l = []
    for m, q in r.items():
        k = S.mesurer(q, dv); ouv = np.where(oc, np.nan, dv)
        l.append([NOM[m], fr(k["densite"]), fr(k["mae"], 2), fr(k["bad2_total"]), fr(total(q, ouv))])
        n["Syn" + dict(sad="Sad", bm="Bm", sgbm="Sgbm", wls="Wls", chemins="Chemins")[m]] = fr(k["bad2_total"])
    table("synthese", l)
    # Écart entre les caméras : précision contre zones cachées.
    bases, l, err, cac = (.05, .1, .2, .3, .4, .6), [], [], []
    for B in bases:
        a, b, dv, oc = E.scene_synthese(B)
        nb = int(np.ceil((dv.max() + 8) / 16) * 16)
        q = S.calculer(a, b, "sgbm", nb)
        z, zv = E.F_SYN * B / q, E.F_SYN * B / dv
        e = 100 * np.abs(z - zv)
        loin = np.isfinite(q) & (zv > 3) & (zv < 5) & ~oc
        err.append(float(np.median(e[loin]))); cac.append(100 * oc.mean())
        l.append([f"{100*B:.0f}", fr(dv.min(), 0) + " à " + fr(dv.max(), 0), nb, fr(100 * np.isfinite(q).mean()), fr(cac[-1]), fr(err[-1]), fr(total(q, dv))])
    table("base", l)
    fig, x = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    cm_ = [100 * B for B in bases]
    x[0].plot(cm_, err, "o-", color=BLEU, ms=6, mec="white"); x[0].set(title="Erreur médiane entre 3 et 5 m", xlabel="Écart entre les caméras (cm)", ylabel="cm", ylim=(0, None))
    x[1].plot(cm_, cac, "o-", color=ORANGE, ms=6, mec="white"); x[1].set(title="Pixels sans correspondant", xlabel="Écart entre les caméras (cm)", ylabel="%", ylim=(0, None))
    fig_("base", fig)
    n |= {"BaseErrPetite": fr(err[0]), "BaseErrGrande": fr(err[-1]), "BaseCachePetite": fr(cac[0]), "BaseCacheGrande": fr(cac[-1])}
    # Contraste de la texture, avec un léger bruit de capteur.
    cs = (0, .02, .05, .1, .2, .5, 1)
    res, ims = {m: [] for m in S.METHODES}, {}
    for k in cs:
        a, b, dv, oc = E.scene_synthese(.2, k)
        al = np.random.default_rng(0)
        a, b = (np.clip(i + al.normal(0, 2, i.shape), 0, 255).astype(np.uint8) for i in (a, b))
        ims[k] = a
        for m in res:
            res[m].append(total(S.calculer(a, b, m, 96), np.where(oc, np.nan, dv)))
    fig, x = plt.subplots(1, 3, figsize=(11, 2.5), layout="constrained")
    for q, k in zip(x, (0, .1, 1)):
        image(q, ims[k], f"Contraste : {100*k:.0f} %")
    fig_("contraste_images", fig)
    courbes("contraste", range(len(cs)), {NOM[m]: (y, COUL[m]) for m, y in res.items()}, "Contraste de la texture (%)", "Pixels visibles faux ou vides (%)",
            ylim=(0, 100), xticks=range(len(cs)), xticklabels=[f"{100*k:.0f}" for k in cs])
    n |= {"ContrasteZero": fr(res["sgbm"][0]), "ContrasteDix": fr(res["sgbm"][3]), "ContrasteDixSad": fr(res["sad"][3]), "ContrasteCent": fr(res["sgbm"][-1])}
    return n


def geometrie():
    n = {}
    fig, a = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for ax, i, t in zip(a, (g, d), ("Image gauche", "Image droite")):
        image(ax, i, t)
        for y in (60, 170, 280, 390):
            ax.axhline(y, color="#ffe14d", lw=1.2)
    fig_("rectification", fig)
    # Profil d'une ligne.
    gr, dr = S.gris(g).astype(float), S.gris(d).astype(float)
    # Le segment de 120 pixels le plus contrasté parmi ceux de distance presque constante.
    y, x0 = max(((y, x) for y in range(20, 480, 4) for x in range(100, 600, 10)
                 if np.isfinite(v[y, x : x + 120]).all() and np.ptp(v[y, x : x + 120]) < 1.5),
                key=lambda p: gr[p[0], p[1] : p[1] + 120].std())
    x1 = x0 + 120
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
    dec = int(round(float(np.nanmedian(v[y, x0:x1]))))
    xs = np.arange(x0, x1)
    ax[0].plot(xs, gr[y, x0:x1], color=BLEU, label="gauche"); ax[0].plot(xs, dr[y, x0:x1], color=ORANGE, label="droite")
    ax[0].set(title="Mêmes positions : les courbes sont décalées", ylabel="niveau de gris"); ax[0].legend(frameon=False, ncols=2, loc="upper right")
    ax[1].plot(xs, gr[y, x0:x1], color=BLEU); ax[1].plot(xs, dr[y, x0 - dec : x1 - dec], color=ORANGE)
    ax[1].set(title=f"Image droite décalée de {dec} pixels : les courbes se superposent", xlabel="position x dans l'image gauche (pixels)", ylabel="niveau de gris")
    fig_("profil", fig)
    n |= {"ProfilDec": str(dec), "ProfilY": str(y), "ProfilX": str(x0)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), layout="constrained")
    zv = G.profondeur(v)
    ax[0].hist(v[connu], 60, color=BLEU); ax[0].set(title="Disparités de référence", xlabel="pixels", ylabel="nombre de pixels")
    ax[1].hist(zv[connu], 60, color=VERT); ax[1].set(title="Profondeurs de référence", xlabel="mètres")
    fig_("histogrammes", fig)
    n |= {"DMin": fr(np.nanmin(v)), "DMax": fr(np.nanmax(v)), "PartConnue": fr(100 * connu.mean())}
    # Vue de dessus : référence et calcul.
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained")
    for q, z, t in zip(ax, (zv, G.profondeur(S.calculer(g, d, "wls"))), ("Référence", "Calcul SGBM + WLS")):
        p, c = G.nuage(z, g)
        k = (p[:, 1] < .55) & (p[:, 1] > -.6)
        p, c = p[k][::3], c[k][::3]
        q.scatter(p[:, 0], p[:, 2], s=.25, c=c / 255., linewidths=0, rasterized=True)
        q.set(title=t, xlabel="X (m)", ylabel="Profondeur Z (m)", aspect="equal"); q.xaxis.set_major_formatter(VIRGULE); q.yaxis.set_major_formatter(VIRGULE)
        q.set(ylim=(1.9, 5.1), xlim=(-1.7, 1.9))
    fig_("dessus", fig)
    # Sensibilité à la calibration, à 2 m, 3 m et 5 m.
    fB = D.FOCALE * D.BASE
    def z(d_, f=D.FOCALE, B=D.BASE, dl=D.DECALAGE): return f * B / (d_ + dl)
    l = []
    for nom, k in (("Focale : $+1\\,\\%$", dict(f=D.FOCALE * 1.01)), ("Écart $B$ : $+1$ mm", dict(B=D.BASE + .001)),
                   ("Décalage $\\delta$ : $+1$ pixel", dict(dl=D.DECALAGE + 1)), ("Disparité : $+1$ pixel", None)):
        x = [nom]
        for z0 in (2, 3, 5):
            d_ = fB / z0 - D.DECALAGE
            x.append(("%+.1f" % (100 * ((z(d_ + 1) if k is None else z(d_, **k)) - z0))).replace(".", "{,}").replace("-", "$-$").replace("+", "$+$"))
        l.append(x)
    table("calibration", l)
    return n


def scenes():
    """Mêmes méthodes, mêmes réglages, sur toutes les scènes réelles de l'application."""
    l, res = [], {}
    fig, ax = plt.subplots(3, 5, figsize=(13, 5.6), layout="constrained")
    ax = ax.T
    for nom, (titre, nb, a, b) in D.SCENES.items():
        i, j, ref, cal = D.charger_scene(nom)
        q = {m: S.calculer(i, j, m, nb) for m in S.METHODES} | {"chemins": E.disparite_chemins(i, j, nb)}
        res[nom] = {m: total(r, ref) for m, r in q.items()}
        gr = S.gris(i).astype(np.float32)
        ecart = np.sqrt(np.maximum(S.moyenne_fenetre(gr**2, 11) - S.moyenne_fenetre(gr, 11) ** 2, 0))
        l.append([titre, fr(100 * (ecart < 5).mean(), 0), *map(fr, res[nom].values())])
        if nom != "moto":
            x = ax[len(l) - 2]
            image(x[0], i, titre)
            image(x[1], ref, cmap=MAG, vmin=5, vmax=70)
            image(x[2], q["wls"], cmap=MAG, vmin=5, vmax=70)
        if nom == "piano":
            zs = [G.profondeur(r, cal["f"], cal["base"], cal["decalage"]) for r in (q["wls"], ref)]
            clavier = [100 * G.distance(z, a, b, f=cal["f"], centre=cal["centre"]) for z in zs]
    fig_("scenes", fig)
    moy = {m: np.mean([r[m] for r in res.values()]) for m in res["moto"]}
    l.append(["\\midrule Moyenne", "", *map(fr, moy.values())])
    table("scenes", l)
    print(res, moy, clavier)
    return {"ClavierEst": fr(clavier[0]), "ClavierVrai": fr(clavier[1]), "SadMoy": fr(moy["sad"]), "BmMoy": fr(moy["bm"]),
            "SgbmMoy": fr(moy["sgbm"]), "WlsMoy": fr(moy["wls"]), "CheminsMoy": fr(moy["chemins"])}


def redressement():
    """Photos déréglées exprès (petites rotations, lumière, bruit, JPEG), puis redressées."""
    from scipy.spatial.transform import Rotation

    def deregler(i, H, alea):
        i = cv2.warpPerspective(i, H, i.shape[1::-1])
        i = np.clip(i * alea.uniform(.9, 1.1) + alea.normal(0, 3, i.shape), 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_COLOR)

    def faux(r, ref, Mg, Md):
        """Mg, Md : trajet complet de chaque photo d'origine jusqu'à la carte r."""
        h, l = ref.shape
        y, x = np.mgrid[:h, :l].astype(float)
        ok = np.isfinite(ref) & (x - ref >= 0)
        pg = A._deplacer(Mg, np.c_[x[ok], y[ok]])
        pd = A._deplacer(Md, np.c_[x[ok] - ref[ok], y[ok]])
        dedans = (pg >= 0).all(1) & (pg[:, 0] < l - 1) & (pg[:, 1] < h - 1)
        pg, vrai = pg[dedans].round().astype(int), (pg - pd)[dedans, 0]
        return 100 * (1 - (np.abs(r[pg[:, 1], pg[:, 0]] - vrai) <= 2).mean())

    lig, sans, avec = [], [], []
    for nom, (titre, *_) in D.SCENES.items():
        i, j, ref, cal = D.charger_scene(nom)
        K = np.array([[cal["f"], 0, i.shape[1] / 2], [0, cal["f"], i.shape[0] / 2], [0, 0, 1]])
        s, a = [], []
        for essai, angle in enumerate((1, 1, 3, 3)):
            alea = np.random.default_rng(essai + 1)
            Hg, Hd = (K @ Rotation.from_euler("xyz", alea.uniform(-angle, angle, 3), degrees=True).as_matrix() @ np.linalg.inv(K) for _ in "gd")
            ig, id_ = deregler(i, Hg, alea), deregler(j, Hd, alea)
            r0 = S.calculer(ig, id_, "wls", 80)
            ng, nd, masque, b = A.redresser(ig, id_)
            assert b["ok"] and not b["inversees"], (nom, essai, b)
            r1 = np.where(masque, S.calculer(ng, nd, "wls", b["nb"]), np.nan)
            s.append(faux(r0, ref, Hg, Hd))
            a.append(faux(r1, ref, b["H"][0] @ Hg, b["H"][1] @ Hd))
            if nom == "moto" and essai == 2:
                fig, ax = plt.subplots(1, 4, figsize=(13, 2.9), layout="constrained")
                image(ax[0], ig, "Photo gauche déréglée")
                image(ax[1], id_, "Photo droite déréglée")
                image(ax[2], r0, "Calcul direct", cmap=MAG, vmin=5, vmax=70)
                image(ax[3], r1, "Calcul après redressement", cmap=MAG, vmin=5, vmax=70)
                fig_("redressement", fig)
        sans += s
        avec += a
        lig.append([titre, fr(np.mean(s), 0), fr(np.mean(a), 0)])
    l = [["Calcul direct", *(x[1] for x in lig), fr(np.mean(sans), 0)], ["Après redressement", *(x[2] for x in lig), fr(np.mean(avec), 0)]]
    table("redressement", l)
    print(l)
    return {"SansRedr": fr(np.mean(sans), 0), "AvecRedr": fr(np.mean(avec), 0)}


def vue3d():
    """Forme obtenue sans calibration, comparée à la vraie profondeur après mise à la même échelle."""
    lig, moy = [], []
    for titre, rapport in (("Sans limite", 1e9), ("Fond au plus 2 fois plus loin", 2.0)):
        e = []
        for nom in D.SCENES:
            i, j, ref, cal = D.charger_scene(nom)
            ng, nd, masque, b = A.redresser(i, j)
            assert b["ok"] and not b["redresse"] and not b["inversees"], (nom, b)
            z = G.profondeur_relative(np.where(masque, S.calculer(ng, nd, "wls", b["nb"]), np.nan), rapport)
            vrai = G.profondeur(ref, cal["f"], cal["base"], cal["decalage"])
            ok = np.isfinite(z) & np.isfinite(vrai)
            z, vrai = z[ok], vrai[ok]
            e.append(100 * np.median(np.abs(z * np.median(vrai) / np.median(z) - vrai) / vrai))
        moy.append(fr(np.mean(e), 0))
        lig.append([titre, *(fr(x, 0) for x in e), moy[-1]])
    table("vue3d", lig)
    print(lig)
    return {"FormeSans": moy[0], "FormeAvec": moy[1]}


if __name__ == "__main__":
    # Sans argument : tout. Avec des noms de parties : seulement celles-ci.
    parties = {f.__name__: f for f in (temps, regions, couts, ablation, reglages, synthese, geometrie, scenes, redressement, vue3d)}
    choix = sys.argv[1:] or list(parties)
    memoire = RACINE / "sorties/etudes.json"
    nombres = json.loads(memoire.read_text(encoding="utf8")) if memoire.exists() else {}
    if "temps" in choix:
        nombres["temps"] = temps()
    with ProcessPoolExecutor(4) as ex:
        for n, f in {n: ex.submit(parties[n]) for n in choix if n != "temps"}.items():
            nombres[n] = f.result()
    memoire.write_text(json.dumps(nombres, indent=1), encoding="utf8")
    with open(RACINE / "rapport/chiffres_etudes.tex", "w", encoding="utf8") as f:
        f.write("% Généré par scripts/etudes.py\n")
        f.writelines(f"\\newcommand{{\\{k}}}{{{x}}}\n" for partie in nombres.values() for k, x in partie.items())
    print(sum(map(len, nombres.values())), "nombres écrits")
