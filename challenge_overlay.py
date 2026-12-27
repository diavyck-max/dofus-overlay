"""Overlay challenge Dofus (lecture d'écran uniquement, aucun clic envoyé au jeu)."""
import base64, ctypes, json, os, sys, time, tkinter as tk
from pathlib import Path
from tkinter import simpledialog
import logging, platform, traceback
import cv2, mss, numpy as np

if sys.platform == "win32":
    ctypes.windll.shcore.SetProcessDpiAwareness(2)

BASE = Path(__file__).parent
MODELES, LOGOS, DIGITS = BASE / "modeles", BASE / "logos", BASE / "chiffres"
logging.basicConfig(filename=BASE / "challenge.log", filemode="w", encoding="utf-8",
                    level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger()

def lire(path, flag=cv2.IMREAD_COLOR):  # gère les accents dans les chemins
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)

def ecrire(path, img):
    cv2.imencode(".png", img)[1].tofile(str(path))

def trouve(zone, logo, seuil=0.82):
    for s in (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15):
        t = cv2.resize(logo, None, fx=s, fy=s)
        if t.shape[0] <= zone.shape[0] and t.shape[1] <= zone.shape[1]:
            if cv2.matchTemplate(zone, t, cv2.TM_CCOEFF_NORMED).max() >= seuil:
                return True
    return False

def compare(img, modele, e, masque):
    t = cv2.resize(modele, None, fx=e, fy=e)
    if t.shape[0] > img.shape[0] or t.shape[1] > img.shape[1]:
        return 9.0, 0, 0
    m = None
    if masque:  # ignore le centre, là où le chiffre change
        h, w = t.shape[:2]
        m = np.full(t.shape, 255, np.uint8)
        m[int(h*.18):int(h*.82), int(w*.22):int(w*.78)] = 0
    r = np.nan_to_num(cv2.matchTemplate(img, t, cv2.TM_SQDIFF_NORMED, mask=m), nan=9.0, posinf=9.0)
    v, _, p, _ = cv2.minMaxLoc(r)
    return v, p[0], p[1]

def cherche(img, modele, echelles, masque=False):
    """Dégrossit en demi-résolution, puis affine autour des meilleurs candidats."""
    petit = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    essais = sorted((compare(petit, modele, e*0.5, masque) + (float(e),) for e in echelles))[:3]
    best = (9.0, 0, 0, 1.0)
    for _, x, y, e in essais:
        h, w = int(modele.shape[0]*e), int(modele.shape[1]*e)
        x0, y0 = max(0, 2*x-8), max(0, 2*y-8)
        v, dx, dy = compare(img[y0:y0+h+16, x0:x0+w+16], modele, e, masque)
        if v < best[0]:
            best = (v, x0+dx, y0+dy, e)
    return best

def forme(img):
    """Isole le chiffre blanc et le normalise."""
    m = (img.min(axis=2) > 200).astype(np.uint8) * 255
    # ne garde que les taches blanches à l'intérieur du cadre (ignore reflets et bords)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    ok = [i for i in range(1, n) if st[i, 0] > 0 and st[i, 1] > 0
          and st[i, 0] + st[i, 2] < W and st[i, 1] + st[i, 3] < H and st[i, 4] >= 12]
    if not ok:
        return None
    hmax = max(st[i, 3] for i in ok)
    ok = [i for i in ok if st[i, 3] >= 0.7 * hmax]
    m = np.isin(lab, ok).astype(np.uint8) * 255
    pts = cv2.findNonZero(m)
    x, y, w, h = cv2.boundingRect(pts)
    out = np.zeros((32, 48), np.uint8)
    w2 = min(48, max(1, round(w * 32 / h)))
    out[:, :w2] = cv2.resize(m[y:y+h, x:x+w], (w2, 32))
    return out

def blanc(img):
    """Pixels blancs du chiffre."""
    return img.min(axis=2) > 200

def differe(a, b):
    return int(np.count_nonzero(blanc(a) ^ blanc(b))) > 25

def est_zero(img):
    """Un « 0 » : un seul chiffre, percé d'un seul trou haut et centré."""
    f = forme(img)
    if f is None:
        return False
    cnts, h = cv2.findContours(f, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    dehors = [i for i in range(len(cnts)) if h[0][i][3] < 0]
    trous = [cnts[i] for i in range(len(cnts)) if h[0][i][3] >= 0 and cv2.contourArea(cnts[i]) > 8]
    if len(dehors) != 1 or len(trous) != 1:
        return False
    x, y, w, ht = cv2.boundingRect(trous[0])
    return ht >= 14 and abs((y + ht / 2) - 16) <= 3

def valeur(img):
    """Nombre de PM si l'image correspond à une référence connue, sinon None."""
    for p in (BASE / "reference").glob("*.png"):
        ref = lire(p)
        if ref.shape == img.shape and not differe(img, ref):
            return int(p.stem)
    return None

def depenses(vals):
    """PM dépensés dans le tour : somme des baisses (les gains sont ignorés)."""
    return sum(max(0, a - b) for a, b in zip(vals, vals[1:]))

def ajuster_ellipse(points):
    if len(points) < 20:
        return None
    centre = points.mean(axis=0)
    echelle = max(1.0, np.abs(points - centre).max())
    normalises = (points - centre) / echelle
    x, y = normalises[:, 0], normalises[:, 1]
    matrice = np.column_stack((x*x, y*y, x, y))
    try:
        a, b, c, d = np.linalg.lstsq(matrice, np.ones(len(points)), rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    if a <= 0 or b <= 0:
        return None
    cx, cy = -c / (2*a), -d / (2*b)
    k = 1 + c*c / (4*a) + d*d / (4*b)
    if k <= 0:
        return None
    rx, ry = echelle * np.sqrt(k/a), echelle * np.sqrt(k/b)
    return centre[0] + echelle*cx, centre[1] + echelle*cy, rx, ry

def ajuster_ellipse_contrainte(points, rx, ry):
    if len(points) < 20 or rx <= 0 or ry <= 0:
        return None
    centre = points.mean(axis=0)
    echelle = max(1.0, np.abs(points - centre).max())
    normalises = (points - centre) / echelle
    x, y = normalises[:, 0], normalises[:, 1]
    rx_n, ry_n = rx / echelle, ry / echelle
    a, b = 1 / (rx_n * rx_n), 1 / (ry_n * ry_n)
    matrice = np.column_stack((x, y, np.ones(len(points))))
    cible = -(a*x*x + b*y*y)
    try:
        c, d, _ = np.linalg.lstsq(matrice, cible, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = -c / (2*a), -d / (2*b)
    erreur = np.mean(np.abs(((x-cx)/rx_n)**2 + ((y-cy)/ry_n)**2 - 1))
    return centre[0] + echelle*cx, centre[1] + echelle*cy, erreur

def chiffre(img):
    f = forme(img)
    if f is None:
        return None
    best, val = 18.0, None  # écart moyen maximal accepté
    for p in DIGITS.glob("*.png"):
        d = cv2.absdiff(f, lire(p, cv2.IMREAD_GRAYSCALE)).mean()
        if d < best:
            best, val = d, int(p.stem.split("_")[0])
    return val

class App:
    def __init__(self):
        DIGITS.mkdir(exist_ok=True); LOGOS.mkdir(exist_ok=True)
        self.root = tk.Tk(); self.root.title("Challenges")
        tk.Button(self.root, text="Relocaliser le jeu", command=lambda: self.cfg.clear()).pack(fill="x")
        tk.Button(self.root, text="Sélectionner la zone de jeu", command=self.selection_zone).pack(fill="x")
        self.info = tk.Label(self.root, text="", width=42); self.info.pack()
        tk.Label(self.root, text="Ce que l'appli voit dans la zone PM :").pack()
        self.apercu = tk.Label(self.root); self.apercu.pack()
        self.question = tk.Label(self.root); self.question.pack()
        self.img_inconnu = tk.Label(self.root); self.img_inconnu.pack()
        self.saisie = tk.Entry(self.root, width=6, justify="center"); self.saisie.pack(pady=4)
        self.saisie.bind("<Return>", self.apprendre)
        self.inconnu = None
        self.ov = tk.Toplevel(self.root); self.ov.overrideredirect(True)
        self.ov.attributes("-topmost", True, "-alpha", 0.88)
        self.ov.geometry("+1400+90")
        self.txt = tk.Label(self.ov, font=("Segoe UI", 18, "bold"), fg="white", bg="#222", padx=16, pady=8)
        self.txt.pack(); self.ov.withdraw()
        if sys.platform == "win32":  # l'overlay laisse passer les clics
            self.ov.update_idletasks()
            u = ctypes.windll.user32
            h = u.GetParent(self.ov.winfo_id())
            u.SetWindowLongW(h, -20, u.GetWindowLongW(h, -20) | 0x80000 | 0x20 | 0x8000000)
        self.map_ov = None
        if sys.platform == "win32":
            self.map_ov = tk.Toplevel(self.root)
            self.map_ov.overrideredirect(True)
            self.map_ov.attributes("-topmost", True, "-transparentcolor", "black", "-alpha", 0.8)
            self.map_canvas = tk.Canvas(self.map_ov, bg="black", highlightthickness=0, bd=0)
            self.map_canvas.pack(fill="both", expand=True)
            self.map_ov.withdraw()
            self.map_ov.update_idletasks()
            u = ctypes.windll.user32
            h = u.GetParent(self.map_ov.winfo_id())
            u.SetWindowLongW(h, -20, u.GetWindowLongW(h, -20) | 0x80000 | 0x20 | 0x8000000)
        self.cfg, self.ref = {}, None
        self.mon = None
        self.sct = mss.MSS()
        self.zone_jeu = None
        self.rayon_reference = (33.0, 16.5)
        self.prudent_sig = None
        self.prudent_sig_candidat = None
        self.prudent_sig_compteur = 0
        self.prudent_geo = None
        self.prudent_derniere_zone = 0.0
        self.selection_active = False
        zone_path = BASE / "zone_jeu.json"
        if zone_path.exists():
            try:
                zone = json.loads(zone_path.read_text(encoding="utf-8"))
                if all(k in zone for k in ("x", "y", "width", "height")):
                    self.zone_jeu = zone
            except Exception:
                log.error(traceback.format_exc())
        self.depart = self.precedent = self.etat = None
        self.absent, self.vu_challenge, self.dernier = 0, 0.0, 0.0
        self.actif, self.essai, self.perdu = None, 0.0, False
        log.info("Python %s | OpenCV %s | mss %s", platform.python_version(), cv2.__version__, mss.__version__)
        log.info("Écrans : %s", self.sct.monitors)
        for p in sorted(MODELES.glob("*.png")) + sorted(LOGOS.glob("*.png")) + sorted(DIGITS.glob("*.png")):
            log.info("Fichier %s/%s", p.parent.name, p.name)
        self.tick(); self.root.mainloop()

    def grab(self, z):
        return np.array(self.sct.grab(z))[:, :, :3].copy()

    def localiser(self):
        """Cherche le losange des PM et le bouton Fin de tour sur tous les écrans."""
        for mon in self.sct.monitors[1:]:
            ecran = self.grab(mon)
            pm = cherche(ecran, lire(MODELES / "pm.png"), (1.0, 0.95, 1.05, 0.9, 1.1, 0.8, 1.2), True)
            tour = cherche(ecran, lire(MODELES / "tour.png"), pm[3] * np.array([0.95, 1, 1.05]))
            ok = pm[0] <= 0.08 and tour[0] <= 0.08
            log.info("Écran %s : losange PM écart=%.3f pos=(%d,%d) échelle=%.2f | Fin de tour écart=%.3f pos=(%d,%d) | %s",
                     mon, *pm, tour[0], tour[1], tour[2], "TROUVÉ" if ok else "REJETÉ (il faut 0.080 ou moins)")
            vu = ecran.copy()
            for (v, x, y, k), nom, couleur in ((pm, "pm", (0, 0, 255)), (tour, "tour", (255, 0, 255))):
                h, w = lire(MODELES / f"{nom}.png").shape[:2]
                cv2.rectangle(vu, (x, y), (x+int(w*k), y+int(h*k)), couleur, 2)
                ecrire(BASE / f"debug_{nom}.png", ecran[y:y+int(h*k), x:x+int(w*k)])
            ecrire(BASE / "debug.png", vu)
            if not ok:
                continue
            self.mon = mon
            e = pm[3]
            def zone(x, y, w, h):
                return dict(left=mon["left"]+int(x), top=mon["top"]+int(y), width=int(w), height=int(h))
            ref = lire(MODELES / "tour.png")
            tw, th = ref.shape[1]*tour[3], ref.shape[0]*tour[3]
            self.cfg = {"challenge": zone(tour[1]+tw, max(0, tour[2]-100*e),
                                          min(500*e, mon["width"]-tour[1]-tw), min(200*e, mon["height"]-tour[2]+100*e)), "pm": zone(pm[1]+4*e, pm[2]+2*e, 38*e, 40*e),
                        "tour": zone(tour[1], tour[2], tw, th)}
            x, y = int(tour[1]), int(tour[2])
            self.ref = ecran[y:y+int(th), x:x+int(tw)].copy()
            return True
        return False

    def tick(self):
        try:
            self.analyse()
        except Exception as e:
            log.error(traceback.format_exc())
            self.info.config(text=str(e)[:60])
        self.root.after(250, self.tick)

    def analyse(self):
        if self.selection_active:
            return
        if not self.cfg:
            if time.time() - self.essai < 5:
                return
            self.essai = time.time()
            if not self.localiser():
                self.ov.withdraw()
                if self.map_ov:
                    self.map_ov.withdraw()
                self.info.config(text="Jeu non repéré : attends ton tour en combat"); return
        if time.time() - self.dernier > 1.5:
            self.dernier = time.time()
            zone = self.grab(self.cfg["challenge"])
            # les deux bottes se ressemblent : on garde le logo le plus proche
            scores = {p.stem: cherche(zone, lire(p), (1.0, 0.9, 1.1))[0]
                      for p in (LOGOS / "zombie.png", LOGOS / "nomade.png", LOGOS / "ldv.png", LOGOS / "prudent.png") if p.exists()}
            log.info("Pictos : %s", {k: round(v, 3) for k, v in scores.items()})
            nom = min(scores, key=scores.get)
            if scores[nom] < 0.06:
                if nom != self.actif:
                    self.depart = self.etat = None
                    if self.map_ov:
                        self.map_ov.withdraw()
                self.actif, self.vu_challenge = nom, time.time()
        if time.time() - self.vu_challenge > 5:
            self.ov.withdraw(); self.depart = self.etat = None
            if self.map_ov:
                self.map_ov.withdraw()
            if time.time() - self.vu_challenge > 20:
                self.perdu = False
            self.info.config(text="Aucun challenge reconnu"); return
        if self.actif == "prudent":
            if self.map_ov is None:
                self.montrer("Prudent : ne termine pas adjacent à un ennemi", "#b3261e")
            elif self.zone_jeu is None:
                self.montrer("Prudent : sélectionne la zone de jeu", "#b3261e")
            else:
                self.ov.withdraw()
                self.analyser_prudent()
            return
        if self.actif == "ldv":
            self.noter("Ligne de vue")
            self.montrer("Reste en ligne de vue d'un ennemi", "#b3261e")
            return
        tour_adverse = self.absent >= 2
        ref, btn = self.ref, self.grab(self.cfg["tour"])
        if cv2.absdiff(ref, btn).mean() < 30:
            self.absent = 0
        else:
            self.absent += 1
        if tour_adverse and self.absent == 0:
            self.depart = None
            self.precedent = None
        vue = self.grab(self.cfg["pm"])
        gros = cv2.resize(vue, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        self.photo = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", gros)[1].tobytes()))
        self.apercu.config(image=self.photo)
        lisible = np.count_nonzero(blanc(vue)) > 40
        stable = lisible and self.precedent is not None and not differe(vue, self.precedent)
        self.precedent = vue
        if self.absent >= 2:  # tour adverse
            self.depart = None
            self.noter("tour adverse")
            self.montrer("❌ Challenge perdu" if self.perdu and self.actif == "zombie" else "Zombie : 1 PM par tour" if self.actif == "zombie" else "Nomade : utilise tous tes PM", "#333")
        elif self.absent == 0 and stable and self.actif == "nomade":
            if est_zero(vue):
                self.noter("Nomade : 0 PM")
                self.montrer("✅ Tous tes PM sont utilisés", "#1b7f3b")
            else:
                self.noter("Nomade : PM restants")
                ecrire(BASE / "debug_chiffre.png", vue)
                self.montrer("👟 Utilise tous tes PM avant de finir", "#c77700")
        elif self.absent == 0 and stable:
            if self.depart is None:
                self.depart = [vue]   # valeurs successives du tour
                ecrire(BASE / "debug_depart.png", vue)
            elif differe(vue, self.depart[-1]):
                self.depart.append(vue)
                ecrire(BASE / "debug_chiffre.png", vue)
            vals = [valeur(i) for i in self.depart]
            inconnues = [i for i, v in zip(self.depart, vals) if v is None]
            if inconnues:
                self.demander(inconnues[0])
            utilise = None if inconnues else depenses(vals)
            if utilise is not None and utilise > 1:
                self.perdu = True
            if self.perdu:
                self.noter("Zombie : challenge perdu")
                self.montrer("❌ Challenge perdu", "#b3261e")
            elif utilise is None and len(self.depart) > 1:
                self.noter(f"PM changés, chiffre inconnu")
                self.montrer("❓ Indique le chiffre dans la fenêtre Challenges", "#555")
            elif utilise == 1:
                self.noter(f"PM utilisé {vals}")
                self.montrer("✋ PM utilisé : ne bouge plus", "#c77700")
            else:
                self.noter(f"PM disponible {vals}")
                self.montrer("👟 Utilise exactement 1 PM", "#1b7f3b")

    def selection_zone(self):
        if self.selection_active:
            return
        self.selection_active = True
        self.ov.withdraw()
        if self.map_ov:
            self.map_ov.withdraw()
        mon = self.mon or self.sct.monitors[1]
        sel = tk.Toplevel(self.root)
        sel.overrideredirect(True)
        sel.attributes("-topmost", True, "-alpha", 0.45)
        sel.geometry(f"{mon['width']}x{mon['height']}{mon['left']:+d}{mon['top']:+d}")
        canvas = tk.Canvas(sel, bg="black", highlightthickness=0, bd=0)
        canvas.pack(fill="both", expand=True)
        canvas.create_text(mon["width"]//2, 40, text="Trace un rectangle autour de la carte Dofus — Échap pour annuler", fill="white", font=("Segoe UI", 18))
        etat = {"debut": None, "rectangle": None}
        def annuler(event=None):
            self.selection_active = False
            sel.destroy()
        def press(event):
            etat["debut"] = (event.x, event.y)
            etat["rectangle"] = canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="red", width=2)
        def motion(event):
            if etat["debut"] is None:
                return
            x0, y0 = etat["debut"]
            canvas.coords(etat["rectangle"], x0, y0, event.x, event.y)
        def release(event):
            if etat["debut"] is None:
                return
            x0, y0 = etat["debut"]
            x, y = min(x0, event.x), min(y0, event.y)
            w, h = abs(event.x-x0), abs(event.y-y0)
            if w < 50 or h < 50:
                annuler()
                return
            self.zone_jeu = {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
            (BASE / "zone_jeu.json").write_text(json.dumps(self.zone_jeu), encoding="utf-8")
            self.selection_active = False
            sel.destroy()
            self.info.config(text="Zone de jeu enregistrée")
        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", motion)
        canvas.bind("<ButtonRelease-1>", release)
        canvas.bind("<Button-3>", annuler)
        canvas.bind("<Escape>", annuler)
        sel.update_idletasks()
        canvas.focus_set()

    def analyser_prudent(self):
        if not self.mon:
            return
        img = self.grab(self.mon)
        ox = oy = 0
        if self.zone_jeu:
            ox, oy = self.zone_jeu["x"], self.zone_jeu["y"]
            img = img[oy:oy+self.zone_jeu["height"], ox:ox+self.zone_jeu["width"]]
        b, g, r = cv2.split(img)
        r16, g16, b16 = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
        masque_original = ((r16 > 170) & (g16 > 20) & (g16 < 120) & (b16 < 80) & (r16 > g16 * 1.8)).astype(np.uint8) * 255
        masque = cv2.dilate(masque_original, np.ones((3, 3), np.uint8))
        n, labels, _, _ = cv2.connectedComponentsWithStats(masque)
        candidats = []
        for i in range(1, n):
            ys, xs = np.where((labels == i) & (masque_original > 0))
            if len(xs) < 20:
                continue
            w, h = xs.max()-xs.min()+1, ys.max()-ys.min()+1
            area = len(xs)
            if area < 40 or w < 8 or h < 8 or not 0.3 < w / h < 6:
                continue
            if area / (w * h) > 0.4:
                continue
            points = np.column_stack((xs, ys))
            candidats.append(points)
        references = []
        for points in candidats:
            ajustement = ajuster_ellipse(points)
            if ajustement is None:
                continue
            _, _, rx, ry = ajustement
            if 20 < rx < 100 and 8 < ry < 50 and 1.2 < rx / ry < 4:
                references.append((rx, ry))
        if references:
            references.sort(key=lambda r: r[0])
            self.rayon_reference = references[len(references)//2]
        rx_ref, ry_ref = self.rayon_reference
        zones = []
        for points in candidats:
            ajustement = ajuster_ellipse_contrainte(points, rx_ref, ry_ref)
            if ajustement is None:
                continue
            cx, cy, erreur = ajustement
            if erreur > 0.4:
                continue
            if not (-50 < cx < img.shape[1] + 50 and -50 < cy < img.shape[0] + 50):
                continue
            cx += ox
            cy += oy
            zones.append((cx, cy))
        if zones:
            self.prudent_derniere_zone = time.time()
        signature = tuple(sorted((int(round(cx/5)*5), int(round(cy/5)*5)) for cx, cy in zones))
        signature += (round(rx_ref), round(ry_ref))
        if signature != self.prudent_sig_candidat:
            self.prudent_sig_candidat = signature
            self.prudent_sig_compteur = 1
        else:
            self.prudent_sig_compteur += 1
        visible = bool(zones)
        if signature != self.prudent_sig and self.prudent_sig_compteur < 3:
            return
        if not visible and self.map_ov.winfo_ismapped() and time.time() - self.prudent_derniere_zone < 2.0:
            return
        geo = f"{self.mon['width']}x{self.mon['height']}{self.mon['left']:+d}{self.mon['top']:+d}"
        if signature == self.prudent_sig and self.prudent_geo == geo and bool(self.map_ov.winfo_ismapped()) == visible:
            return
        if geo != self.prudent_geo:
            self.map_ov.geometry(geo)
            self.prudent_geo = geo
        if signature != self.prudent_sig:
            self.map_canvas.delete("all")
            dx, dy = rx_ref * 1.7, ry_ref * 1.7
            for cx, cy in zones:
                for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    px, py = cx + sx * dx, cy + sy * dy
                    self.map_canvas.create_polygon(px, py-dy, px+dx, py, px, py+dy, px-dx, py, fill="red", outline="", stipple="gray25")
            self.prudent_sig = signature
        if visible:
            self.map_ov.deiconify()
        else:
            self.map_ov.withdraw()

    def demander(self, img):
        """Affiche un chiffre inconnu à nommer (une seule fois par nombre)."""
        if self.inconnu is None:
            self.inconnu = img.copy()
            gros = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            self.photo2 = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", gros)[1].tobytes()))
            self.img_inconnu.config(image=self.photo2)
            self.question.config(text="Quel est ce nombre ? Tape-le puis Entrée")

    def apprendre(self, event=None):
        n = self.saisie.get().strip()
        if self.inconnu is None or not n.isdigit():
            return
        ecrire(BASE / "reference" / f"{int(n)}.png", self.inconnu)
        log.info("Chiffre appris : %s", n)
        self.inconnu = None
        self.saisie.delete(0, "end"); self.img_inconnu.config(image=""); self.question.config(text="")

    def noter(self, etat):
        if etat != self.etat:
            self.etat = etat
            self.info.config(text=etat)
            log.info(etat)

    def montrer(self, texte, fond):
        self.txt.config(text=texte, bg=fond); self.ov.deiconify()

if __name__ == "__main__":
    App()
