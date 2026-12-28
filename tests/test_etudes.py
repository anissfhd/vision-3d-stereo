import numpy as np
import pytest

from vision3d import etudes as E, stereo as S


def paire(decalage=10):
    droite = np.random.default_rng(1).integers(0, 255, (80, 160), dtype=np.uint8)
    return np.roll(droite, decalage, axis=1), droite


@pytest.mark.parametrize("nom", list(E.COUTS))
def test_chaque_cout_retrouve_un_decalage_constant(nom):
    g, d = paire()
    r = S.choisir(E.COUTS[nom](g, d, 32, 7))[10:-10, 45:-10]
    assert abs(np.nanmedian(r) - 10) < 0.2


def test_census_ignore_un_changement_de_lumiere():
    img = np.random.default_rng(0).integers(0, 200, (30, 40), dtype=np.uint8)
    assert np.array_equal(E.census(img), E.census(img + 40))


def test_chemins_retrouvent_un_decalage_constant():
    g, d = paire()
    r = E.disparite_chemins(g, d, 32)[10:-10, 45:-10]
    assert np.isfinite(r).all() and abs(np.median(r) - 10) < 0.2


def test_un_trou_prend_la_disparite_du_fond():
    r = E.boucher_trous(np.array([[20, np.nan, np.nan, 8, 8]], np.float32))
    assert r.tolist() == [[20, 8, 8, 8, 8]]


def test_scene_de_synthese_coherente():
    g, d, v, cache = E.scene_synthese()
    # Un pixel visible doit avoir presque la même couleur dans les deux vues.
    y, x = np.mgrid[: v.shape[0], : v.shape[1]]
    xd = np.round(x - v).astype(int)
    ok = ~cache & (xd >= 0)
    ecart = np.abs(S.gris(g).astype(int)[ok] - S.gris(d).astype(int)[y[ok], xd[ok]])
    assert np.median(ecart) <= 3 and v.min() > 0
