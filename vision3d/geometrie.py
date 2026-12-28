"""De la disparité à la profondeur, puis au nuage de points 3D."""
import numpy as np

from .donnees import BASE, CENTRE, DECALAGE, FOCALE


def profondeur(disp, f=FOCALE, base=BASE, decalage=DECALAGE):
    """Z = f * B / (d + decalage), en mètres."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = f * base / (disp + decalage)
    return np.where(np.isfinite(disp) & (z > 0), z, np.nan).astype(np.float32)


def profondeur_relative(disp, rapport=2.0):
    """Profondeur sans calibration, sans unité : 1 = le plus proche.

    Le décalage des points très lointains est inconnu. On le choisit pour que le fond soit
    au plus `rapport` fois plus loin que le premier plan (2 : valeur typique de nos 6 scènes).
    """
    vus = disp[np.isfinite(disp)]
    if not vus.size:
        return np.full(disp.shape, np.nan, np.float32)
    loin, proche = np.percentile(vus, [2, 98])
    decalage = max(0.0, (proche - rapport * loin) / (rapport - 1))
    return ((proche + decalage) / (np.maximum(disp, loin) + decalage)).astype(np.float32)


def nuage(z, image, f=FOCALE, centre=CENTRE, pas=1, z_max=np.inf):
    """Points (X, Y, Z) en mètres et leurs couleurs."""
    v, u = np.mgrid[: z.shape[0] : pas, : z.shape[1] : pas]
    zz = z[::pas, ::pas]
    ok = np.isfinite(zz) & (zz < z_max)
    zz, u, v = zz[ok], u[ok], v[ok]
    pts = np.stack([(u - centre[0]) * zz / f, (v - centre[1]) * zz / f, zz], 1)
    coul = image[::pas, ::pas][ok]
    if coul.ndim == 1:
        coul = np.repeat(coul[:, None], 3, 1)
    return pts.astype(np.float32), coul.astype(np.uint8)


def ecrire_ply(chemin, pts, coul):
    """Fichier lisible par MeshLab, Blender ou la visionneuse 3D de Windows."""
    t = np.empty(len(pts), [("p", "<f4", 3), ("c", "u1", 3)])
    t["p"], t["c"] = pts * [1, -1, -1], coul
    entete = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(chemin, "wb") as fic:
        fic.write((entete % len(pts)).encode())
        fic.write(t.tobytes())


def rendre(pts, coul, angle=0.0, elevation=0.0, taille=(500, 741), f=FOCALE, recul=0.0):
    """Photographie le nuage depuis un autre point de vue (tampon de profondeur)."""
    pivot = np.array([0, 0, np.median(pts[:, 2])])
    a, e = np.radians(angle), np.radians(elevation)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    q = (pts - pivot) @ (rx @ ry).T + pivot + [0, 0, recul]
    ok = q[:, 2] > 0.2
    q, c = q[ok], coul[ok]
    h, l = taille
    img, zb = np.full((h, l, 3), 255, np.uint8), np.full((h, l), np.inf)
    ordre = np.argsort(-q[:, 2])          # du plus loin au plus proche
    q, c = q[ordre], c[ordre]
    u = np.round(q[:, 0] * f / q[:, 2] + l / 2).astype(int)
    v = np.round(q[:, 1] * f / q[:, 2] + h / 2).astype(int)
    for dy in (0, 1):
        for dx in (0, 1):
            uu, vv = u + dx, v + dy
            k = (uu >= 0) & (uu < l) & (vv >= 0) & (vv < h)
            plus_pres = np.full((h, l), np.inf)
            np.minimum.at(plus_pres, (vv[k], uu[k]), q[k, 2])
            devant = q[k, 2] <= plus_pres[vv[k], uu[k]]
            devant &= q[k, 2] < zb[vv[k], uu[k]] - 1e-3
            img[vv[k][devant], uu[k][devant]] = c[k][devant]
            zb = np.minimum(zb, plus_pres)
    return img


def anaglyphe(gauche, droite):
    """Image rouge/cyan à regarder avec des lunettes 3D."""
    a = droite.copy()
    a[..., 0] = gauche[..., 0]
    return a


def point_3d(z, u, v, f=FOCALE, centre=CENTRE, r=4):
    """Position (X, Y, Z) d'un pixel ; Z = médiane d'un petit voisinage."""
    zone = z[max(v - r, 0) : v + r + 1, max(u - r, 0) : u + r + 1]
    if not np.isfinite(zone).any():
        return None
    zz = float(np.nanmedian(zone))
    return np.array([(u - centre[0]) * zz / f, (v - centre[1]) * zz / f, zz])


def distance(z, a, b, **k):
    """Distance réelle, en mètres, entre deux pixels a = (u, v) et b = (u, v)."""
    pa, pb = point_3d(z, *a, **k), point_3d(z, *b, **k)
    return None if pa is None or pb is None else float(np.linalg.norm(pa - pb))
