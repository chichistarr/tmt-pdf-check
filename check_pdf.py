import os, sys, json, re, subprocess, tempfile, difflib, glob
import pytesseract
import numpy as np
import cv2
from PIL import Image

def words(s):
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"[^a-z0-9' ]", " ", s).split()

def coverage(expected, page_words):
    """Share of expected words found on the page, allowing small OCR errors."""
    if not expected:
        return 0.0
    page_set = set(page_words)
    hit = 0
    for w in expected:
        if w in page_set:
            hit += 1
        elif len(w) > 3 and difflib.get_close_matches(w, page_set, n=1, cutoff=0.8):
            hit += 1
    return hit / len(expected)

def render(pdf, page, outdir, dpi=60):
    subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", pdf, f"{outdir}/p"],
                   check=True, capture_output=True)
    f = sorted(glob.glob(f"{outdir}/p-*{page}.png"))[-1]
    return f

_cache = {}
def page_text(pdf, page, outdir):
    if page in _cache:
        return _cache[page]
    f = render(pdf, page, outdir)
    im = Image.open(f).convert("L")
    im = im.resize((im.width * 2, im.height * 2))
    t = pytesseract.image_to_string(im)
    os.remove(f)
    _cache[page] = t
    return t

def page_count(pdf):
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    return int(re.search(r"Pages:\s+(\d+)", out).group(1))

def to_page(v):
    try:
        n = int(v)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None

def find_best(pdf, exp, total, tmp, skip=None):
    best = (0, None)
    for p in range(1, total + 1):
        if p == skip:
            continue
        s = coverage(exp, words(page_text(pdf, p, tmp)))
        if s > best[0]:
            best = (s, p)
        if s >= 0.9:
            break
    return best


# ---------- eye and hair colour spot-check ----------
_face_c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_eye_c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
_page_cache = {}

def render_bgr(pdf, page, dpi=72):
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["pdfimages", "-j", "-f", str(page), "-l", str(page), pdf, f"{t}/i"], capture_output=True)
        imgs = [f for f in glob.glob(f"{t}/i-*") if f.lower().endswith((".jpg", ".ppm", ".png"))]
        if len(imgs) == 1:
            im = cv2.imread(imgs[0])
            if im is not None and min(im.shape[:2]) >= 600:
                return im
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", pdf, f"{t}/p"],
                       check=True, capture_output=True)
        return cv2.imread(glob.glob(f"{t}/p-*.png")[0])

def eye_label(roi):
    hh, ww = roi.shape[:2]
    core = roi[int(hh * .2):int(hh * .8), int(ww * .2):int(ww * .8)]
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    ok = (s_ > 55) & (v > 45)
    n = max(core.shape[0] * core.shape[1], 1)
    blue = (ok & (h >= 85) & (h <= 135)).sum() / n
    green = (ok & (h >= 38) & (h < 85)).sum() / n
    if blue >= 0.04 and blue >= green:
        return "blue"
    if green >= 0.04:
        return "green"
    return "brown"

def hair_label(im, face):
    x, y, w, h = face
    y0 = max(y - int(h * 0.22), 0); y1 = max(y + int(h * 0.05), y0 + 4)
    strip = im[y0:y1, x + int(w * 0.2):x + int(w * 0.8)]
    if strip.size == 0:
        return None
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    skin = (hsv[:, 0] >= 5) & (hsv[:, 0] <= 22) & (hsv[:, 1] >= 60) & (hsv[:, 1] <= 190) & (hsv[:, 2] >= 140)
    sel = hsv[~skin] if (~skin).sum() > 60 else hsv
    v = float(np.median(sel[:, 2]))
    return "dark" if v < 90 else "light"

def analyse_page(pdf, page):
    if page in _page_cache:
        return _page_cache[page]
    im = render_bgr(pdf, page)
    res = {"eyes": None, "hair": None}
    if im is not None:
        g = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        faces = _face_c.detectMultiScale(g, 1.1, 6, minSize=(80, 80))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            roi = g[fy:fy + int(fh * 0.65), fx:fx + fw]
            eyes = _eye_c.detectMultiScale(roi, 1.1, 5, minSize=(int(fw * 0.12), int(fw * 0.12)))
            if len(eyes) >= 2:
                eyes = sorted(eyes, key=lambda b: b[2] * b[3], reverse=True)[:2]
                labs = [eye_label(im[fy + ey:fy + ey + eh, fx + ex:fx + ex + ew]) for (ex, ey, ew, eh) in eyes]
                res["eyes"] = max(set(labs), key=labs.count)
            res["hair"] = hair_label(im, (fx, fy, fw, fh))
    _page_cache[page] = res
    return res

EYE_WORDS = {"blue": "blue", "green": "green", "brown": "brown", "dark": "brown", "black": "brown"}
HAIR_WORDS = {"black": "dark", "dark brown": "dark", "dark": "dark", "brown": "light", "brunette": "light",
              "blonde": "light", "blond": "light", "light": "light", "yellow": "light"}

def target_of(what):
    w = (what or "").lower()
    if "darker" in w or "lighter" in w:
        return None, None
    if "eye" in w:
        for k, v in EYE_WORDS.items():
            if k in w:
                return "eyes", v
    if "hair" in w:
        for k in sorted(HAIR_WORDS, key=len, reverse=True):
            if k in w:
                return "hair", HAIR_WORDS[k]
    return None, None

def colour_check(pdf, total, kind, target, page, what):
    pages = [page] if page else list(range(1, total + 1))
    checked, match, miss, noface = 0, 0, [], 0
    for p in pages:
        if p > total:
            continue
        got = analyse_page(pdf, p)[kind]
        if got is None:
            noface += 1
            continue
        checked += 1
        if got == target:
            match += 1
        else:
            miss.append(p)
    label = "Eye color" if kind == "eyes" else "Hair color"
    if checked == 0:
        return {"kind": "visual", "page": page, "trust": 50,
                "status": "Cannot be confirmed automatically (%s). No clear face was found on the pages checked, so please look at them." % what}
    ratio = match / checked
    trust = 75 if ratio >= 0.85 else (50 if ratio >= 0.5 else 20)
    if kind == "hair":
        word = "dark" if target == "dark" else "lighter than dark"
        txt = "%s (%s): read as %s on %d of %d pages where it could be checked (%d%%)." % (label, what, word, match, checked, round(ratio * 100))
        if target == "light":
            trust = min(trust, 50)
            txt += " Only dark versus lighter hair can be told apart, not blonde versus brown."
    else:
        txt = "%s (%s): read as %s on %d of %d pages where it could be checked (%d%%)." % (label, target, target, match, checked, round(ratio * 100))
    if miss:
        txt += " Pages that do not match: %s." % ", ".join(str(p) for p in miss[:12]) + (" and more" if len(miss) > 12 else "")
    if noface:
        txt += " No clear face on %d pages (not checked)." % noface
    txt += " This is a spot-check, not proof."
    return {"kind": "visual", "page": page, "trust": trust, "status": txt}

def evaluate(pdf, plan):
    """plan = {"text_changes":[{"page":47 or null,"text":"..."}], "visual_changes":[{"page":5 or null,"what":"eyes blue"}]}"""
    results = []
    total = page_count(pdf)
    with tempfile.TemporaryDirectory() as tmp:
        for c in plan.get("text_changes", []):
            pg = to_page(c.get("page")); exp = words(c["text"])
            if pg is None:
                best = find_best(pdf, exp, total, tmp)
                if best[0] >= 0.85:
                    results.append({"kind": "text", "page": None, "trust": round(best[0] * 100),
                                    "status": "The new text is on page %d (%d%% match). The brief did not name a page, so please confirm that is the right one." % (best[1], round(best[0] * 100))})
                else:
                    results.append({"kind": "text", "page": None, "trust": 5,
                                    "status": "NOT found anywhere in the book (best match %d%%). The change looks missing." % round(best[0] * 100)})
                continue
            if pg > total:
                results.append({"kind": "text", "page": pg, "trust": 0, "status": "Page number is outside the file (%d pages)." % total}); continue
            here = coverage(exp, words(page_text(pdf, pg, tmp)))
            if here >= 0.85:
                results.append({"kind": "text", "page": pg, "trust": round(here * 100), "status": "Implemented. The new text is on this page (%d%% match)." % round(here * 100)})
            elif here >= 0.5:
                results.append({"kind": "text", "page": pg, "trust": round(here * 100), "status": "Partly there (%d%% match). Please check the wording." % round(here * 100)})
            else:
                best = find_best(pdf, exp, total, tmp, skip=pg)
                if best[0] >= 0.85:
                    results.append({"kind": "text", "page": pg, "trust": 10, "status": "NOT on this page (%d%% match). The new text is on page %d (%d%%). Check which page was meant." % (round(here * 100), best[1], round(best[0] * 100))})
                else:
                    results.append({"kind": "text", "page": pg, "trust": 5, "status": "NOT found (%d%% on this page, best %d%% elsewhere). The change looks missing." % (round(here * 100), round(best[0] * 100))})
        for v in plan.get("visual_changes", []):
            pg = to_page(v.get("page")); what = v.get("what", "visual change")
            kind, target = target_of(what)
            if kind:
                try:
                    results.append(colour_check(pdf, total, kind, target, pg, what)); continue
                except Exception:
                    pass
            results.append({"kind": "visual", "page": pg, "trust": 50,
                            "status": "Cannot be confirmed automatically (%s). %s" % (what, "Please look at this page." if pg else "It applies to the whole book, so please spot-check several pages.")})
    return results

def format_report(results, total_pages):
    if not results:
        return "I could not find any changes in the brief to check."
    overall = round(sum(r["trust"] for r in results) / len(results))
    visual_only = all(r["kind"] == "visual" for r in results)
    overall_line = ("*Overall:* these are spot-checks, not proof, so please look at the pages listed." if visual_only
                    else "*Overall trust: %d%%.* Items to look at first are listed first." % overall)
    lines = ["*File check against the brief* (%d pages in the file)" % total_pages, overall_line]
    for r in sorted(results, key=lambda r: r["trust"]):
        flag = ":red_circle:" if r["trust"] < 50 else (":large_yellow_circle:" if r["trust"] < 85 else ":large_green_circle:")
        label = ("Page %d" % r["page"]) if r["page"] else "Whole book"
        lines.append("%s %s, trust %d%%: %s" % (flag, label, r["trust"], r["status"]))
    lines.append("")
    lines.append("_Text is read from the page image, so small misreads are possible. Eye and hair color are spot-checked from the faces the tool can find, and are not proof._")
    lines.append("*Before SFA:* get Chichi's and the CS on shift's OK, add the correct file to Byteex, remove the hold, then SFA.")
    return "\n".join(lines)

if __name__ == "__main__":
    pdf = sys.argv[1]; plan = json.loads(sys.argv[2])
    res = evaluate(pdf, plan)
    print(format_report(res, page_count(pdf)))
