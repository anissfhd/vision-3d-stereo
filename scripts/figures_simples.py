"""Figures annotées de la présentation simplifiée."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vision3d import donnees as D, geometrie as G, stereo as S

FIG = RACINE / "rapport/figures"
ORANGE, BLEU, NOIR = "#f47230", "#257de0", "#191919"
g, d, v = D.charger_moto()
zv = G.profondeur(v)
boite = lambda c: dict(fc=c, ec="none", pad=4)


def lire(a, x, y):
    return float(np.nanmedian(a[y - 4:y + 5, x - 4:x + 5]))


def enregistrer(fig, nom):
    fig.savefig(FIG / f"{nom}.pdf", bbox_inches="tight", dpi=170)
    fig.savefig(RACINE / "sorties" / f"{nom}.png", bbox_inches="tight", dpi=90)
    plt.close(fig)


# 1. Le même point dans les deux photos : le phare (proche) et le carton (loin).
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
for ax, img, titre in zip(axes, (g, d), ("Photo de gauche", "Photo de droite")):
    ax.imshow(img)
    ax.set_title(titre, fontsize=15)
    ax.set(xlim=(420, 740), ylim=(300, 90))
    ax.axis("off")
for x, y, c, nom in ((541, 155, "#dc3c3d", "phare"), (645, 235, BLEU, "carton")):
    dec = lire(v, x, y)
    axes[0].plot(x, y, "o", ms=16, mfc="none", mec=c, mew=4)
    axes[1].plot(x, y, "o", ms=16, mfc="none", mec=c, mew=2, ls="", alpha=.6)
    axes[1].plot(x - dec, y, "o", ms=16, mfc="none", mec=c, mew=4)
    axes[1].annotate("", (x - dec, y), (x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=4))
    bas = y + 32 if nom == "carton" else y - 30
    axes[1].text(x - dec / 2, bas, f"{nom} : {dec:.0f} pixels", color="white", fontsize=13, weight="bold", ha="center", bbox=boite(c))
    axes[0].text(x, bas, nom, color="white", fontsize=13, weight="bold", ha="center", bbox=boite(c))
    print(nom, round(dec, 1), round(lire(zv, x, y), 2))
enregistrer(fig, "simple_decalage")

# 2. Lire une carte de profondeur.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
axes[0].imshow(g)
z = G.profondeur(S.calculer(g, d, "wls"))
im = axes[1].imshow(z, cmap="magma_r", vmin=2, vmax=5)
for ax, t in zip(axes, ("La photo", "La carte de profondeur calculée")):
    ax.set_title(t, fontsize=15)
    ax.axis("off")
for x, y in ((541, 155), (230, 195), (645, 235), (235, 50)):
    for ax in axes:
        ax.plot(x, y, "o", ms=8, color=BLEU, mec="white", mew=1.5)
        ax.text(x, y - 18, f"{lire(z, x, y):.1f} m".replace(".", ","), color="white", fontsize=13, weight="bold", ha="center", bbox=boite(NOIR))
b = fig.colorbar(im, ax=axes[1], shrink=.85, ticks=[2, 3, 4, 5])
b.ax.set_yticklabels(["2 m (proche)", "3 m", "4 m", "5 m (loin)"], fontsize=12)
enregistrer(fig, "simple_carte")

# 3. Avant / après : méthode simple et meilleure méthode.
noms = dict(sad="1. SAD : notre code", bm="2. StereoBM", sgbm="3. SGBM", wls="4. SGBM + filtre WLS")
fig, axes = plt.subplots(1, 4, figsize=(14, 2.9), layout="constrained")
cm = plt.get_cmap("magma").copy()
cm.set_bad("white")
for ax, (m, n) in zip(axes, noms.items()):
    r = S.calculer(g, d, m)
    ax.imshow(np.ma.masked_invalid(r), cmap=cm, vmin=5, vmax=62)
    ax.set_title(n, fontsize=15)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
enregistrer(fig, "simple_methodes")

# 4. Texture : une zone facile, une zone difficile.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained", width_ratios=[1.48, 1, 1])
axes[0].imshow(g)
for ax, (x, y, c, t) in zip(axes[1:], ((400, 285, "#0a8f1e", "Facile : beaucoup de détails"), (240, 60, "#dc3c3d", "Difficile : tout se ressemble"))):
    axes[0].add_patch(plt.Rectangle((x - 40, y - 40), 80, 80, fill=False, ec=c, lw=3))
    ax.imshow(g[y - 40:y + 40, x - 40:x + 40], interpolation="nearest")
    ax.set_title(t, fontsize=14)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(c); s.set_linewidth(4)
axes[0].axis("off")
enregistrer(fig, "simple_texture")

# 5. Images seules pour le schéma d'ensemble.
pts, coul = G.nuage(z, g)
plt.imsave(FIG / "droite.png", d)
plt.imsave(FIG / "vue3d.png", G.rendre(pts, coul, -18, 4, recul=.35))
