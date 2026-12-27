"""Enregistre la démo de l'application LightShift toute seule (vidéo + captures pour GitHub).

L'application doit déjà tourner avec les vrais modèles, par exemple :
    $env:MODEL_BACKEND="protocol"; python -m uvicorn app.api.main:app --port 8005

Puis, dans une autre fenêtre :
    pip install playwright imageio-ffmpeg
    python scripts/enregistrer_demo.py --url http://127.0.0.1:8005

Le programme ouvre Microsoft Edge (ou Chrome) sans fenêtre, déroule le scénario de démonstration,
et écrit dans demo_enregistree/ :
    demo_brute.mp4      la vidéo (sous-titres compris)
    etapes.json         le moment de chaque étape (sert au montage)
    captures/*.png      les captures pour le README
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

W, H = 1440, 900

OVERLAY_JS = """
() => {
  if (document.getElementById('demo-cap')) return;
  const css = document.createElement('style');
  css.textContent = `
    #demo-cap { position: fixed; left: 50%; bottom: 28px; transform: translateX(-50%); z-index: 99999;
      max-width: 980px; padding: 14px 26px; border-radius: 14px; background: rgba(16,24,31,.92); color: #fff;
      font: 600 21px/1.4 system-ui, sans-serif; text-align: center; box-shadow: 0 10px 30px rgba(0,0,0,.35);
      transition: opacity .35s; opacity: 0; pointer-events: none; }
    #demo-cap b { color: #F2B33D; font-weight: 700; }
    #demo-cursor { position: fixed; z-index: 100000; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
      background: rgba(242,179,61,.85); border: 2px solid #fff; box-shadow: 0 2px 8px rgba(0,0,0,.4);
      transition: left .55s ease, top .55s ease; pointer-events: none; left: 50%; top: 50%; }
    #demo-cursor.click { animation: demo-pulse .45s ease; }
    @keyframes demo-pulse { 0% { box-shadow: 0 0 0 0 rgba(242,179,61,.8); } 100% { box-shadow: 0 0 0 26px rgba(242,179,61,0); } }
    #demo-card { position: fixed; inset: 0; z-index: 100001; display: grid; place-items: center; background: #16212A;
      color: #fff; font-family: system-ui, sans-serif; text-align: center; transition: opacity .6s; }
    #demo-card h1 { font-size: 64px; margin: 18px 0 8px; } #demo-card p { font-size: 26px; color: #B7C4CC; margin: 6px 0; }
    #demo-card img { width: 120px; height: 120px; } #demo-card small { display: block; margin-top: 26px; font-size: 19px; color: #7F919C; }
  `;
  document.head.appendChild(css);
  const cap = document.createElement('div'); cap.id = 'demo-cap'; document.body.appendChild(cap);
  const cur = document.createElement('div'); cur.id = 'demo-cursor'; document.body.appendChild(cur);
}
"""


class Demo:
    def __init__(self, page, out: Path):
        self.page, self.out, self.t0, self.steps = page, out, time.time(), []

    def setup(self):
        self.page.evaluate(OVERLAY_JS)

    def caption(self, html: str | None):
        self.page.evaluate("""(h) => { const c = document.getElementById('demo-cap');
            if (h) { c.innerHTML = h; c.style.opacity = 1; } else { c.style.opacity = 0; } }""", html)

    def mark(self, name: str):
        self.steps.append({"etape": name, "t": round(time.time() - self.t0, 2)})
        print(f"  [{self.steps[-1]['t']:6.1f} s] {name}", flush=True)

    def pause(self, s: float):
        self.page.wait_for_timeout(int(s * 1000))

    def point(self, loc):
        loc.scroll_into_view_if_needed()
        box = loc.bounding_box()
        if box:
            self.page.evaluate("([x, y]) => { const c = document.getElementById('demo-cursor'); c.style.left = x + 'px'; c.style.top = y + 'px'; }",
                               [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
            self.pause(0.7)

    def click(self, loc, wait=True, timeout=300):
        self.point(loc)
        self.page.evaluate("() => { const c = document.getElementById('demo-cursor'); c.classList.remove('click'); void c.offsetWidth; c.classList.add('click'); }")
        loc.click()
        if wait:
            self.idle(timeout)

    def idle(self, timeout=300):
        """Attend que toutes les analyses en cours soient finies (vrais modèles sur CPU : parfois lent)."""
        self.page.wait_for_timeout(400)
        self.page.wait_for_load_state("networkidle", timeout=timeout * 1000)
        self.page.wait_for_timeout(500)

    def shot(self, name: str, full=False):
        self.caption(None)
        self.page.evaluate("() => document.getElementById('demo-cursor').style.opacity = 0")
        self.pause(0.5)
        (self.out / "captures").mkdir(exist_ok=True)
        self.page.screenshot(path=str(self.out / "captures" / f"{name}.png"), full_page=full)
        self.page.evaluate("() => document.getElementById('demo-cursor').style.opacity = 1")

    def card(self, title: str, lines: list[str], small: str = "", seconds: float = 4.5):
        logo = self.page.evaluate("() => (document.querySelector('.brand-logo') || {}).src || ''")
        self.page.evaluate("""([logo, t, lines, small]) => { const d = document.createElement('div'); d.id = 'demo-card';
            d.innerHTML = `<div>${logo ? `<img src="${logo}" alt="">` : ''}<h1>${t}</h1>${lines.map((l) => `<p>${l}</p>`).join('')}
            ${small ? `<small>${small}</small>` : ''}</div>`; document.body.appendChild(d); }""", [logo, title, lines, small])
        self.pause(seconds)
        self.page.evaluate("() => { const d = document.getElementById('demo-card'); d.style.opacity = 0; setTimeout(() => d.remove(), 650); }")
        self.pause(0.8)

    def go(self, tab: str):
        self.click(self.page.locator(f'.views a[data-view="{tab}"]'), wait=False)
        self.page.wait_for_timeout(900)
        self.idle()


def scenario(d: Demo):
    p = d.page
    btn = lambda sel: p.locator(sel).first
    light = lambda label: p.locator("#lights button", has_text=label).first

    d.card("LightShift", ["Contrôle qualité qui ne se laisse pas tromper par la lumière",
                          "PatchCore · MVTec AD · vrais modèles de l'étude"],
           "Projet de Machine Learning, ENSA Berrechid · Équipe EQ09")
    d.mark("intro")

    # 1. Pièce saine, lumière normale
    d.go("inspection")
    d.click(btn('#categories button:has-text("Écrou")'))
    d.click(btn('#methods [data-method="baseline"]'))
    d.caption("Une pièce <b>saine</b> sous la lumière normale de l'atelier")
    d.click(btn('[data-example="good"]:visible'))
    d.pause(3.5)
    d.mark("saine_normale")

    # 2. Lumière jaune forte : fausse alerte du modèle d'origine
    d.caption("La lumière change : lampe <b>jaune</b>, intensité forte")
    d.click(light("Lumière jaune"))
    d.click(btn('#severity [data-sev="3"]'))
    d.pause(1.5)
    d.caption("Le modèle d'origine voit un défaut sur une pièce saine : <b>fausse alerte</b>")
    d.pause(4)
    d.shot("02-fausse-alerte-lumiere")
    d.mark("fausse_alerte")

    # 3. LightShift corrige
    d.caption("Même pièce, même lumière, avec <b>LightShift</b> (normalisation + seuil recalculé)")
    d.click(btn('#methods [data-method="lightshift"]'))
    d.pause(4)
    d.mark("lightshift_conforme")

    # 4. Curseur avant / après et trois méthodes côte à côte
    d.caption("Avant / après : à gauche le modèle d'origine, à droite LightShift")
    d.click(btn("#compareBtn"))
    d.pause(1.5)
    handle = p.locator("#cmpHandle")
    if handle.is_visible():
        box = handle.bounding_box()
        if box:
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            for dx in (-160, 160, 0):
                p.evaluate("([x, y]) => { const c = document.getElementById('demo-cursor'); c.style.left = x + 'px'; c.style.top = y + 'px'; }", [x + dx, y])
                p.mouse.move(x, y); p.mouse.down(); p.mouse.move(x + dx, y, steps=25); p.mouse.up()
                x += dx
                d.pause(1.3)
    d.click(btn("#compareBtn"), wait=False)
    d.pause(0.8)
    duo = p.locator("#duoTitle")
    duo.scroll_into_view_if_needed()
    d.caption("Les trois méthodes sur la même pièce : origine, B3 et LightShift")
    d.pause(4.5)
    d.shot("04-comparaison-cote-a-cote")
    d.mark("cote_a_cote")
    p.evaluate("() => window.scrollTo({ top: 0, behavior: 'smooth' })")
    d.pause(1)

    # 5. Vrai défaut
    d.caption("Une pièce vraiment <b>abîmée</b> : LightShift trouve le défaut et le localise")
    d.click(btn('[data-example="bad"]:visible'))
    d.pause(4.5)
    d.shot("01-defaut-detecte")
    d.mark("defaut")

    # 6. Recalibration du modèle d'origine
    d.click(btn('[data-example="good"]:visible'))
    d.click(btn('#methods [data-method="baseline"]'))
    d.go("recalibration")
    d.caption("Recalibration : quelques pièces saines sous la nouvelle lumière suffisent (B3)")
    d.pause(2.5)
    d.click(btn("#recalBtn"))
    d.pause(4)
    d.shot("03-recalibration")
    d.mark("recalibration")
    d.go("inspection")
    d.caption("Après recalibration, la même pièce saine redevient <b>conforme</b>")
    d.click(btn('[data-example="good"]:visible'))
    d.pause(4)
    d.shot("03-apres-recalibration")
    d.mark("apres_recalibration")

    # 7. Dérive des scores
    d.go("derive")
    d.caption("Dérive : le score de la pièce sous chaque lumière (calcul en cours…)")
    d.click(btn("#driftBtn"), timeout=1200)
    d.caption("Le score du modèle d'origine dérive avec la lumière ; LightShift reste stable")
    d.pause(5)
    d.shot("05-derive-des-scores")
    d.mark("derive")

    # 8. Historique
    d.go("historique")
    d.caption("Historique : chaque inspection est enregistrée et exportable en CSV")
    d.pause(4.5)
    d.shot("06-historique")
    d.mark("historique")

    # 9. Surveillance
    d.go("surveillance")
    d.caption("Surveillance du service : état, nombre d'analyses et seuils actifs")
    d.pause(6)
    d.shot("07-surveillance")
    d.mark("surveillance")

    # 10. Résultats de l'étude
    d.go("etude")
    d.pause(2)
    d.caption("Résultats de l'étude, lus dans les fichiers du protocole : fausses alertes <b>56 % → 9 %</b>")
    d.pause(4.5)
    d.shot("08-resultats-etude")
    d.mark("resultats")
    for sec, text in [("#etCmpTitle", "Face aux autres méthodes : <b>DUA</b> et <b>STFPM</b>, sur les mêmes images"),
                      ("#etExtraTitle", "Sur trois pièces jamais vues, méthode figée : le gain se confirme"),
                      ("#etShiftTitle", "Lumière par lumière, avec leurs intervalles")]:
        loc = p.locator(sec)
        if loc.count():
            p.evaluate("(s) => document.querySelector(s).scrollIntoView({ behavior: 'smooth', block: 'start' })", sec)
            d.caption(text)
            d.pause(4.5)
    d.mark("resultats_fin")
    d.caption(None)
    d.card("LightShift", ["Fausses alertes sous lumière changée : 56 % → 9 %",
                          "Rappel 93 % · F1 0,936 · confirmé sur bottle, tile et wood"],
           "github.com/WissalCHEIKH/LightShift-PatchCore", seconds=5)
    d.mark("fin")


def api(url: str, path: str, method="GET"):
    req = urllib.request.Request(url.rstrip("/") + path, method=method)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read() or b"null")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8005")
    ap.add_argument("--out", type=Path, default=Path("demo_enregistree"))
    ap.add_argument("--browser", default="msedge", help="msedge, chrome ou chromium")
    ap.add_argument("--executable", help="chemin d'un navigateur (facultatif)")
    ap.add_argument("--allow-demo", action="store_true", help="accepter le modèle de démonstration (tests seulement)")
    a = ap.parse_args()

    try:
        h = api(a.url, "/health")
    except Exception as e:
        sys.exit(f"Application injoignable à {a.url} : lancez-la d'abord ({e}).")
    if h.get("model_backend") != "protocol" and not a.allow_demo:
        sys.exit(f"L'application tourne avec « {h.get('model_backend')} » et non avec les vrais modèles. "
                 "Relancez-la avec $env:MODEL_BACKEND=\"protocol\".")

    out = a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "video").mkdir(parents=True)

    with sync_playwright() as pw:
        kw = {"headless": True}
        if a.executable:
            kw["executable_path"] = a.executable
        elif a.browser != "chromium":
            kw["channel"] = a.browser
        browser = pw.chromium.launch(**kw)

        # Préchauffage (non filmé) : charge les modèles, efface l'historique et les recalibrations.
        print("Préchauffage des modèles (peut prendre 1 à 2 minutes)…", flush=True)
        warm = browser.new_page(viewport={"width": W, "height": H})
        warm.goto(a.url + "/#inspection")
        warm.wait_for_load_state("networkidle", timeout=600_000)
        for ex in ("good", "bad"):
            warm.locator(f'[data-example="{ex}"]:visible').first.click()
            warm.wait_for_timeout(500)
            warm.wait_for_load_state("networkidle", timeout=600_000)
        warm.close()
        try:
            api(a.url, "/calibrate/metal_nut?method=baseline", "DELETE")
        except Exception:
            pass
        try:
            api(a.url, "/history", "DELETE")
        except Exception:
            pass

        print("Enregistrement…", flush=True)
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(out / "video"),
                                  record_video_size={"width": W, "height": H}, accept_downloads=True)
        page = ctx.new_page()
        page.goto(a.url + "/#inspection")
        page.wait_for_load_state("networkidle", timeout=600_000)
        d = Demo(page, out)
        d.setup()
        d.t0 = time.time()
        try:
            scenario(d)
        finally:
            (out / "etapes.json").write_text(json.dumps(d.steps, ensure_ascii=False, indent=1), encoding="utf-8")
            video = page.video.path() if page.video else None
            ctx.close()
            browser.close()

    # Remet la limite d'origine pour ne pas laisser l'application recalibrée après la démo.
    try:
        api(a.url, "/calibrate/metal_nut?method=baseline", "DELETE")
    except Exception:
        pass

    webm = Path(video)
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(webm), "-vf", "scale=1280:-2,fps=30",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
                        str(out / "demo_brute.mp4")], check=True)
        webm.unlink()
        shutil.rmtree(out / "video", ignore_errors=True)
        print(f"\nTerminé : {out / 'demo_brute.mp4'} ({(out / 'demo_brute.mp4').stat().st_size / 1e6:.0f} Mo)")
    except Exception as e:
        print(f"\nTerminé, vidéo non compressée ({e}) : {webm}")
    print(f"Captures : {out / 'captures'}")
    zp = shutil.make_archive(str(out.parent / "demo_enregistree"), "zip", out)
    print(f"À m'envoyer : {zp}")


if __name__ == "__main__":
    main()
