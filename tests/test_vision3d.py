import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision3d import donnees as D, geometrie as G, stereo as S


def test_moyenne_fenetre_egale_calcul_direct():
    a = np.random.default_rng(0).random((20, 25), dtype=np.float32)
    p = np.pad(a, 2, mode="edge")
    attendu = np.array([[p[y:y + 5, x:x + 5].mean() for x in range(25)] for y in range(20)])
    assert np.allclose(S.moyenne_fenetre(a, 5), attendu, atol=1e-5)


@pytest.mark.parametrize("methode", list(S.METHODES))
def test_decalage_constant(methode):
    droite = np.random.default_rng(1).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    gauche = np.roll(droite, 10, axis=1)
    r = S.calculer(gauche, droite, methode, 32)[20:-20, 50:-20]
    assert abs(np.nanmedian(r) - 10) < 0.2


def test_julesz_retrouve_le_mot():
    g, d, v = D.stereogramme("3D")
    r = S.disparite_sad(g, d, 24, 9, coherence=False)
    assert (np.abs(r - v)[:, 24:] <= 1).mean() > 0.9


def test_profondeur_formule_et_invalides():
    z = G.profondeur(np.array([10.0, np.nan]), f=1000, base=0.2, decalage=0)
    assert z[0] == pytest.approx(20) and np.isnan(z[1])


def test_profondeur_relative_sans_calibration():
    z = G.profondeur_relative(np.array([[60.0, 30.0, 10.0, np.nan]]))
    assert np.isnan(z[0, 3]) and z[0, 0] < z[0, 1] < z[0, 2]      # l'ordre est gardé
    assert z[0, 0] == pytest.approx(1, abs=0.05) and z[0, 2] == pytest.approx(2, abs=0.05)
    assert np.isnan(G.profondeur_relative(np.full((2, 2), np.nan))).all()


@pytest.mark.parametrize("nom", ["moto", "chaise", "piano", "table", "poubelle"])
def test_profondeur_relative_proche_de_la_vraie_forme(nom):
    _, _, v, c = D.charger_scene(nom)
    vraie = G.profondeur(v, c["f"], c["base"], c["decalage"])
    z = G.profondeur_relative(v)
    z = z * np.nanmedian(vraie) / np.nanmedian(z)
    assert np.nanmedian(np.abs(z - vraie) / vraie) < 0.1


def test_distance_entre_deux_pixels():
    z = np.full((100, 100), 2.0, np.float32)
    assert G.distance(z, (20, 50), (70, 50), f=100, centre=(50, 50)) == pytest.approx(1.0)


def test_scene_reelle_sgbm():
    g, d, v = D.charger_moto()
    m = S.mesurer(S.calculer(g, d, "sgbm"), v)
    assert m["densite"] > 90 and m["bad2"] < 8


def test_fenetre_sgbm_trop_grande_refusee():
    a = np.zeros((40, 80), np.uint8)
    with pytest.raises(ValueError):
        S.calculer(a, a, "sgbm", 16, 15)


def test_ply(tmp_path):
    G.ecrire_ply(tmp_path / "a.ply", np.ones((5, 3), np.float32), np.zeros((5, 3), np.uint8))
    b = (tmp_path / "a.ply").read_bytes()
    assert b"element vertex 5" in b and len(b.split(b"end_header\n")[1]) == 5 * 15


@pytest.mark.parametrize("nom", list(D.SCENES))
def test_scenes_completes(nom):
    g, d, v, c = D.charger_scene(nom)
    assert g.shape == d.shape and g.shape[:2] == v.shape
    assert np.nanmax(v) < D.SCENES[nom][1]      # la recherche va assez loin
    z = G.profondeur(v, c["f"], c["base"], c["decalage"])
    assert 1 < np.nanmin(z) and np.nanmax(z) < 10


def test_echelle_du_piano():
    # 52 touches blanches de 23,5 mm : environ 122 cm.
    _, _, v, c = D.charger_scene("piano")
    z = G.profondeur(v, c["f"], c["base"], c["decalage"])
    assert abs(G.distance(z, *D.SCENES["piano"][2:], f=c["f"], centre=c["centre"]) - 1.222) < 0.05
