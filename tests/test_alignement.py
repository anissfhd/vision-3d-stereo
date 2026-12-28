import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from vision3d import alignement as A, donnees as D, stereo as S


def tourner(img, angle, dy=0):
    h, l = img.shape[:2]
    M = cv2.getRotationMatrix2D((l / 2, h / 2), angle, 1)
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (l, h))


@pytest.fixture(scope="module")
def poubelle():
    return D.charger_scene("poubelle")


def test_photos_droites_inchangees(poubelle):
    g, d = poubelle[:2]
    g2, d2, _, b = A.redresser(g, d)
    assert b["ok"] and not b["redresse"] and not b["inversees"]
    assert np.array_equal(g, g2) and np.array_equal(d, d2)


def test_photo_tournee_est_corrigee(poubelle):
    g, d, v, _ = poubelle
    tournee = tourner(d, 2, 5)
    g2, d2, masque, b = A.redresser(g, tournee)
    assert b["ok"] and b["avant"] > 3 and b["apres"] < 0.5
    # La poubelle est plus proche que le mur : son décalage doit rester plus grand.
    r = np.where(masque, S.calculer(g2, d2, "wls", b["nb"]), np.nan)
    centre = A._deplacer(b["H"][0], np.argwhere(np.isfinite(v))[::200, ::-1].astype(float)).round().astype(int)
    ref = v[np.isfinite(v)][::200]
    dedans = (centre >= 0).all(1) & (centre[:, 0] < g.shape[1]) & (centre[:, 1] < g.shape[0])
    calc = r[centre[dedans, 1], centre[dedans, 0]]
    ok = np.isfinite(calc)
    assert ok.mean() > 0.8 and np.corrcoef(calc[ok], ref[dedans][ok])[0, 1] > 0.9


def test_photos_inversees_remises_en_ordre(poubelle):
    g, d = poubelle[:2]
    g2, d2, _, b = A.redresser(d, g)
    assert b["ok"] and b["inversees"] and np.array_equal(g, g2) and np.array_equal(d, d2)


def test_photos_impossibles_refusees(poubelle):
    g = poubelle[0]
    blanc = np.full_like(g, 240)
    assert A.redresser(g, g)[3]["identiques"]
    assert not A.redresser(blanc, blanc)[3]["ok"]
    assert not A.redresser(g, np.roll(g, -40, 0))[3]["ok"]   # déplacée en hauteur seulement


def charger(images):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    for i, img in enumerate(images):
        app.get("file_uploader")[i].upload(f"{i}.png", cv2.imencode(".png", img[..., ::-1])[1].tobytes(), "image/png")
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize("cas", ["tournee", "inversee", "identique", "blanche"])
def test_messages_de_l_application(poubelle, cas):
    g, d = poubelle[:2]
    blanc = np.full_like(g, 240)
    images = {"tournee": (g, tourner(d, 2)), "inversee": (d, g), "identique": (g, g), "blanche": (blanc, blanc)}[cas]
    app = charger(images)
    textes = " ".join(e.value for e in [*app.success, *app.warning, *app.error])
    assert {"tournee": "redressées", "inversee": "inversées", "identique": "identiques", "blanche": "impossible"}[cas] in textes


@pytest.mark.parametrize("cas, attendue", [("droites", True), ("tournee", True), ("inversee", True), ("identique", False), ("blanche", False)])
def test_vue_3d_des_photos_importees(poubelle, cas, attendue):
    g, d = poubelle[:2]
    blanc = np.full_like(g, 240)
    images = {"droites": (g, d), "tournee": (g, tourner(d, 2)), "inversee": (d, g), "identique": (g, g), "blanche": (blanc, blanc)}[cas]
    assert ("Vos photos en 3D" in [s.value for s in charger(images).subheader]) == attendue
