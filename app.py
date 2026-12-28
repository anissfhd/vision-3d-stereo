"""Démonstration interactive : voir la profondeur avec deux images."""
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from vision3d import alignement as A, donnees as D, geometrie as G, stereo as S

st.set_page_config(page_title="Vision 3D", page_icon="🏍️", layout="wide")
st.markdown("<style>.block-container{padding-top:2.6rem}</style>", unsafe_allow_html=True)
# #000004 est réservé par le thème de Streamlit : on part d'un noir voisin.
GRAPHE = {"displaylogo": False}
MAGMA = ["#050210", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf"]


def fr(x, n=1):
    """Nombre avec une virgule décimale."""
    return f"{x:.{n}f}".replace(".", ",")


@st.cache_data
def scene(nom):
    return D.charger_scene(nom)


@st.cache_data(show_spinner="Calcul de la profondeur…")
def calcul(g, d, methode, nb_disp, w, bruit=0):
    if bruit:
        alea = np.random.default_rng(0)
        g, d = (np.clip(i + alea.normal(0, bruit, i.shape), 0, 255).astype(np.uint8) for i in (g, d))
    t = cv2.getTickCount()
    r = S.calculer(g, d, methode, nb_disp, w)
    return g, d, r, 1000 * (cv2.getTickCount() - t) / cv2.getTickFrequency()


@st.cache_data(show_spinner="Redressement des photos…")
def redresser(g, d):
    return A.redresser(g, d)


def lignes(g, d):
    """Les deux photos côte à côte, avec des lignes horizontales pour comparer les hauteurs."""
    img = np.hstack([g, d])
    for y in range(img.shape[0] // 12, img.shape[0], img.shape[0] // 6):
        cv2.line(img, (0, y), (img.shape[1], y), (255, 214, 0), 2)
    return img


def carte(a, titre, unite, couleurs=MAGMA, inverse=False, bornes=(None, None), hauteur=390):
    f = go.Figure(go.Heatmap(z=np.round(a, 3), colorscale=couleurs, reversescale=inverse, zmin=bornes[0], zmax=bornes[1],
                             colorbar=dict(title=unite, thickness=12),
                             hovertemplate="x=%{x}  y=%{y}<br><b>%{z:.2f} " + unite + "</b><extra></extra>"))
    f.update_yaxes(autorange="reversed", scaleanchor="x", visible=False)
    f.update_xaxes(visible=False, constrain="domain")
    f.update_layout(title=titre, height=hauteur, separators=", ", margin=dict(l=0, r=0, t=36, b=0), plot_bgcolor="white")
    return f


def vue_3d(pts, coul, hauteur=520, metres=True):
    if len(pts) > 70000:
        k = np.random.default_rng(0).choice(len(pts), 70000, replace=False)
        pts, coul = pts[k], coul[k]
    # 256 couleurs numérotées : bien plus rapide à dessiner que 70 000 couleurs en texte.
    q = Image.fromarray(coul[None]).quantize(256)
    indices = np.asarray(q)[0].astype(np.int16)
    rvb = (q.getpalette() + [0] * 768)[:768]
    palette = [[i / 255, "rgb(%d,%d,%d)" % tuple(rvb[3 * i : 3 * i + 3])] for i in range(256)]
    f = go.Figure(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 2], z=-pts[:, 1], mode="markers",
        marker=dict(size=2.2, color=indices, cmin=0, cmax=255, colorscale=palette),
        hovertemplate="à %{y:.2f} m<extra></extra>" if metres else None, hoverinfo=None if metres else "skip"))
    f.update_layout(height=hauteur, margin=dict(l=0, r=0, t=0, b=0), scene=dict(
        xaxis_title="X (m)", yaxis_title="Profondeur (m)", zaxis_title="Hauteur (m)", aspectmode="data",
        camera=dict(eye=dict(x=-.3, y=-.95, z=.08), center=dict(x=.03, y=0, z=-.13))))
    if not metres:   # photos sans calibration : pas de graduations trompeuses
        f.update_scenes(xaxis=dict(title="Largeur", showticklabels=False), yaxis=dict(title="Profondeur", showticklabels=False),
                        zaxis=dict(title="Hauteur", showticklabels=False))
    return f


with st.sidebar:
    st.header("Réglages")
    nom = st.selectbox("Scène", list(D.SCENES), format_func=lambda n: D.SCENES[n][0], key="scene")
    methode = st.selectbox("Méthode", list(S.METHODES), index=3, format_func=S.METHODES.get, key="methode")
    w = st.slider("Taille de la fenêtre", 5 if methode == "bm" else 3, S.FENETRE_MAX[methode], S.FENETRE[methode], 2,
                  key=f"w_{methode}", help="Petite : précise mais instable. Grande : stable mais floue.")
    nb = st.select_slider("Décalage maximal cherché", [16, 32, 48, 64, 80, 96], D.SCENES[nom][1], key=f"nb_{nom}")
    bruit = st.slider("Bruit ajouté aux images", 0, 40, 0, 5)
    st.caption("Sujet 30 – Introduction to Depth Estimation and 3D Vision")

st.title("Voir la profondeur avec deux images")
g0, d0, verite, calib = scene(nom)
g, d, disp, ms = calcul(g0, d0, methode, nb, w, bruit)
metres = dict(f=calib["f"], base=calib["base"], decalage=calib["decalage"])
camera = dict(f=calib["f"], centre=calib["centre"])
z, zv = G.profondeur(disp, **metres), G.profondeur(verite, **metres)
bornes = tuple(np.nanpercentile(zv, [1, 99]))
loin = float(np.ceil(np.nanmax(zv) * 13) / 10)
t1, t2, t3, t4, t5, t6 = st.tabs(["1. Le principe", "2. Carte de profondeur", "3. Scène 3D", "4. Mesurer", "5. Le mot caché", "6. Vos images"])

@st.fragment
def onglet_principe():
    a, b = st.columns([1, 1.25])
    with a:
        st.subheader("Un objet proche se décale plus")
        Z = st.slider("Distance de l'objet (m)", 1.0, 10.0, 2.5, .1)
        B = st.slider("Écart entre les caméras (cm)", 5, 40, 19) / 100
        dec = D.FOCALE * B / Z
        x, y = st.columns(2)
        x.metric("Décalage", f"{dec:.0f} pixels")
        y.metric("Effet d'une erreur de 1 px", fr(100 * Z / (dec - 1) if dec > 1 else np.nan) + " cm")
        st.write("Éloignez l'objet : le décalage diminue. C'est ce décalage qui donne la distance.")
        with st.expander("Voir la formule"):
            st.latex(r"Z = \frac{f\,B}{d}")
            st.caption("Z : distance, f : focale en pixels, B : écart entre les caméras, d : décalage.")
    with b:
        f = go.Figure()
        for cx, nom in ((-B / 2, "Caméra gauche"), (B / 2, "Caméra droite")):
            f.add_trace(go.Scatter(x=[cx, 0], y=[0, Z], mode="lines+markers", line=dict(color="#257de0", width=2), marker=dict(size=11), name=nom, hoverinfo="skip"))
            f.add_annotation(x=cx, y=0, text=nom, yshift=-20, xshift=-45 if cx < 0 else 45, showarrow=False)
        f.add_trace(go.Scatter(x=[0], y=[Z], mode="markers", marker=dict(size=20, color="#f47230"), hoverinfo="skip"))
        f.add_annotation(x=0, y=Z, text=f"Objet à {fr(Z)} m", yshift=24, showarrow=False)
        f.update_layout(height=430, showlegend=False, margin=dict(l=0, r=0, t=10, b=10), plot_bgcolor="white", title="")
        f.update_xaxes(range=[-.45, .45], visible=False)
        f.update_yaxes(range=[-.9, 11], title="Distance (m)", gridcolor="#e7e7e7")
        st.plotly_chart(f, width="stretch", config=GRAPHE)


with t1:
    onglet_principe()

with t2:
    m = S.mesurer(disp, verite) if np.isfinite(disp).any() else None
    if m:
        c = st.columns(4)
        c[0].metric("Pixels avec réponse", fr(m["densite"]) + " %")
        c[1].metric("Erreur moyenne", fr(m["mae"], 2) + " px")
        c[2].metric("Faux ou sans réponse", fr(m["bad2_total"]) + " %", help="Erreur de plus de 2 pixels, ou aucune réponse")
        c[3].metric("Temps de calcul", f"{ms:.0f} ms")
    a, b = st.columns(2)
    with a:
        st.markdown("**Image gauche**")
        st.image(g, width="stretch")
        st.markdown("**Image droite**")
        st.image(d, width="stretch")
    with b:
        st.plotly_chart(carte(z, "Profondeur calculée (survolez l'image)", "m", inverse=True, bornes=bornes), width="stretch", config=GRAPHE)
        choix = st.radio("Comparer avec", ["Vérité terrain", "Carte des erreurs"], horizontal=True)
        if choix == "Vérité terrain":
            st.plotly_chart(carte(zv, "Profondeur réelle (Middlebury)", "m", inverse=True, bornes=bornes), width="stretch", config=GRAPHE)
        else:
            st.plotly_chart(carte(np.abs(disp - verite), "Erreur sur le décalage", "px", "Reds", bornes=(0, 8)), width="stretch", config=GRAPHE)


@st.fragment
def onglet_3d():
    a, b = st.columns(2)
    source = a.radio("Points", ["Profondeur calculée", "Vérité terrain"], horizontal=True)
    zmax = b.slider("Masquer ce qui est plus loin que (m)", float(np.ceil(np.nanmin(zv) * 10) / 10), loin, loin, .1, key=f"zmax_{nom}")
    pts, coul = G.nuage(z if source == "Profondeur calculée" else zv, g, z_max=zmax, **camera)
    st.caption(f"{len(pts):,} points, 70 000 affichés au maximum. Glissez pour tourner, molette pour zoomer.".replace(",", " ", 1))
    st.plotly_chart(vue_3d(pts, coul), width="stretch", config=GRAPHE)


with t3:
    onglet_3d()


@st.fragment
def onglet_mesure():
    A, B = D.SCENES[nom][2:]
    a, b = st.columns([1, 2])
    h, l = z.shape
    with a:
        st.subheader("Distance entre deux points")
        xa = st.slider("Point A : horizontal", 0, l - 1, A[0], key=f"xa_{nom}")
        ya = st.slider("Point A : vertical", 0, h - 1, A[1], key=f"ya_{nom}")
        xb = st.slider("Point B : horizontal", 0, l - 1, B[0], key=f"xb_{nom}")
        yb = st.slider("Point B : vertical", 0, h - 1, B[1], key=f"yb_{nom}")
        est, vrai = G.distance(z, (xa, ya), (xb, yb), **camera), G.distance(zv, (xa, ya), (xb, yb), **camera)
        st.metric("Distance calculée", f"{fr(100 * est)} cm" if est else "pas de réponse ici")
        st.metric("Distance de référence (Middlebury)", f"{fr(100 * vrai)} cm" if vrai else "inconnue ici")
    with b:
        img = g.copy()
        cv2.line(img, (xa, ya), (xb, yb), (244, 114, 48), 3, cv2.LINE_AA)
        for p, n in (((xa, ya), "A"), ((xb, yb), "B")):
            cv2.circle(img, p, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, 6, (244, 114, 48), -1, cv2.LINE_AA)
            for coul, e in (((0, 0, 0), 6), ((255, 255, 255), 2)):
                cv2.putText(img, n, (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, .8, coul, e, cv2.LINE_AA)
        st.image(img, width="stretch")
        if nom == "piano":
            st.caption("Repère : le clavier d'un piano de 88 touches mesure environ 122 cm.")
        if nom == "moto":
            st.caption("L'échelle vient de la calibration publiée. Une Yamaha Maxim fait en réalité 1,37 à 1,45 m entre les roues : "
                       "la forme est juste, mais l'échelle publiée semble trop petite (voir le rapport).")


with t4:
    onglet_mesure()


@st.fragment
def onglet_mot():
    st.subheader("Un mot invisible dans chaque image, visible seulement avec les deux")
    mot = st.text_input("Mot à cacher (sans accent)", "EMSI", max_chars=8).strip() or "3D"
    mot = mot.encode("ascii", "ignore").decode() or "3D"
    jg, jd, _ = D.stereogramme(mot)
    a, b = st.columns(2)
    a.image(jg, "Image gauche : des points au hasard", width="stretch")
    b.image(jd, "Image droite : des points au hasard", width="stretch")
    if st.toggle("Révéler le mot"):
        st.plotly_chart(carte(S.disparite_sad(jg, jd, 24, 9, coherence=False), "Décalage calculé", "px", bornes=(0, 16)), width="stretch", config=GRAPHE)


with t5:
    onglet_mot()

with t6:
    st.write("Chargez deux photos de la même scène, prises **côte à côte** : la première, puis un petit pas vers la droite.")
    auto = st.toggle("Redresser automatiquement les photos", True, key="auto",
                     help="Corrige les petites rotations d'un appareil tenu à la main et remet les photos dans le bon ordre.")
    a, b = st.columns(2)
    fg, fd = a.file_uploader("Image gauche", ["png", "jpg", "jpeg"]), b.file_uploader("Image droite", ["png", "jpg", "jpeg"])
    if fg and fd:
        lire = lambda f: cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        ig, id_ = lire(fg), lire(fd)
        if ig is None or id_ is None:
            st.error("Une des deux images est illisible.")
        elif ig.shape != id_.shape:
            st.error("Les deux images doivent avoir la même taille.")
        else:
            k = min(1, 800 / max(ig.shape))
            ig, id_ = (cv2.cvtColor(cv2.resize(i, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in (ig, id_))
            avant, cherche, masque, bilan = (ig, id_), nb, None, None
            if auto:
                ig, id_, masque, bilan = redresser(ig, id_)
                if bilan["ok"]:
                    cherche = bilan["nb"]
                    if bilan["inversees"]:
                        st.warning("Les photos étaient inversées : le programme les a remises dans le bon ordre.")
                    if bilan["redresse"]:
                        st.success(f"Photos redressées : l'écart de hauteur passe de {fr(bilan['avant'])} à {fr(bilan['apres'])} pixel.")
                    else:
                        st.success("Les photos sont déjà bien alignées : aucune correction n'était nécessaire.")
                elif bilan["identiques"]:
                    st.error("Les deux photos sont presque identiques, sans relief visible. Déplacez l'appareil vers la droite entre les deux.")
                elif bilan["trop_ecartees"]:
                    st.error("L'appareil a trop bougé, ou pas sur le côté. Reprenez les photos avec un déplacement plus petit, vers la droite.")
                else:
                    st.error("Redressement impossible : pas assez de détails communs. La carte ci-dessous n'est pas fiable.")
            a, b = st.columns(2)
            a.image(ig, width="stretch")
            if not (bilan and (bilan["identiques"] or bilan["trop_ecartees"])):
                _, _, r, _ = calcul(ig, id_, methode, cherche, w)
                if masque is not None:
                    r = np.where(masque, r, np.nan)
                b.plotly_chart(carte(r, "Décalage (grand = proche)", "px"), width="stretch", config=GRAPHE)
                st.caption("Sans calibration, on obtient l'ordre des distances, pas des mètres.")
                if (bilan is None or bilan["ok"]) and np.isfinite(r).any():
                    st.subheader("Vos photos en 3D")
                    haut, large = r.shape
                    pts, coul = G.nuage(G.profondeur_relative(r), ig, f=large, centre=(large / 2, haut / 2))
                    st.plotly_chart(vue_3d(pts, coul, metres=False), width="stretch", config=GRAPHE, key="nuage_photos")
                    st.caption("Glissez pour tourner, molette pour zoomer. Vue approximative : la caméra est inconnue, "
                               "donc la scène peut être un peu étirée ou aplatie, et les distances ne sont pas en mètres.")
            if bilan and bilan["redresse"] and bilan["ok"]:
                with st.expander("Voir les photos avant et après"):
                    st.image(lignes(*avant), "Avant : un même détail n'est pas à la même hauteur", width="stretch")
                    st.image(lignes(ig, id_), "Après : un même détail est sur la même ligne", width="stretch")
