import os, sys, json, re, subprocess, tempfile, difflib, glob
import pytesseract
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
            results.append({"kind": "visual", "page": pg, "trust": 50,
                            "status": "Cannot be confirmed automatically (%s). %s" % (what, "Please look at this page." if pg else "It applies to the whole book, so please spot-check several pages.")})
    return results

def format_report(results, total_pages):
    if not results:
        return "I could not find any changes in the brief to check."
        overall = round(sum(r["trust"] for r in results) / len(results))
    visual_only = all(r["kind"] == "visual" for r in results)
    overall_line = ("*Overall:* nothing here can be confirmed automatically, so please check these by eye." if visual_only
                    else "*Overall trust: %d%%.* Items to look at first are listed first." % overall)
    lines = ["*File check against the brief* (%d pages in the file)" % total_pages, overall_line]
    for r in sorted(results, key=lambda r: r["trust"]):
        flag = ":red_circle:" if r["trust"] < 50 else (":large_yellow_circle:" if r["trust"] < 85 else ":large_green_circle:")
        label = ("Page %d" % r["page"]) if r["page"] else "Whole book"
        lines.append("%s %s, trust %d%%: %s" % (flag, label, r["trust"], r["status"]))
    lines.append("")
    lines.append("_Text is read from the page image, so small misreads are possible. Visual changes such as eye or hair color are never confirmed automatically._")
    lines.append("*Before SFA:* get Chichi's and the CS on shift's OK, add the correct file to Byteex, remove the hold, then SFA.")
    return "\n".join(lines)

if __name__ == "__main__":
    pdf = sys.argv[1]; plan = json.loads(sys.argv[2])
    res = evaluate(pdf, plan)
    print(format_report(res, page_count(pdf)))
