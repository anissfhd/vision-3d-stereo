from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("methode", ["sad", "bm", "sgbm", "wls"])
def test_application_sans_erreur(methode):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    app.selectbox(key="methode").set_value(methode).run()
    assert not app.exception


def test_reglages_extremes_et_mot_cache():
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    app.select_slider[0].set_value(16)
    app.sidebar.slider[1].set_value(40)
    app.text_input[0].set_value("été")
    app.toggle[0].set_value(True)
    app.run()
    assert not app.exception


def test_images_importees():
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    if not len(app.get("file_uploader")) or not hasattr(app.get("file_uploader")[0], "upload"):
        pytest.skip("import de fichiers non simulable avec cette version")
    for i, nom in enumerate(("gauche.png", "droite.png")):
        app.get("file_uploader")[i].upload(nom, (RACINE / "data" / nom).read_bytes(), "image/png")
    app.run()
    assert not app.exception


@pytest.mark.parametrize("scene", ["chaise", "piano", "table", "poubelle", "tuyaux"])
def test_chaque_scene_sans_erreur(scene):
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    app.selectbox(key="scene").set_value(scene).run()
    assert not app.exception
    assert "pas de réponse ici" not in [m.value for m in app.metric]
