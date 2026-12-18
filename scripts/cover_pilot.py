"""Cover candidates where a small character (the model) pilots a Kinetix gadget, drawn with a
Vertex AI Gemini image model (project from GOOGLE_CLOUD_PROJECT; auth via gcloud).

Each call is logged with its list-price cost to .cache/covers_pilot/costs.tsv (gitignored).

    uv run python scripts/cover_pilot.py gen NAME PROMPT_FILE [model] [ref.png ...]
    uv run python scripts/cover_pilot.py finish A.png B.png C.png   # 1600x900 covers + sheet.png
"""
import base64
import datetime
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, ".cache", "covers_pilot")
PROJECT = os.environ["GOOGLE_CLOUD_PROJECT"]   # a project with Vertex AI enabled
PRICE = {"gemini-3.1-flash-image": 0.067, "gemini-3-pro-image": 0.134,
         "gemini-2.5-flash-image": 0.039}   # USD per output image (2K where supported), list price
TITLE = "RL Made Gemma 4 a Gadget Specialist, Not Yet a Physicist"


def gen(name, prompt_file, model="gemini-3.1-flash-image", *refs):
    prompt = open(prompt_file).read().strip()
    tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    url = (f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/"
           f"models/{model}:generateContent")
    img_cfg = {"aspectRatio": "16:9"}
    if "2.5" not in model:
        img_cfg["imageSize"] = "2K"
    parts = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(open(r, "rb").read()).decode()}}
             for r in refs]
    parts.append({"text": prompt})
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": img_cfg}}
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=300))
    except urllib.error.HTTPError as e:
        print(e.code, e.read()[:800].decode())
        sys.exit(1)
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    n, path = 0, None
    for c in out.get("candidates", []):
        for p in c.get("content", {}).get("parts", []):
            if "inlineData" in p:
                path = os.path.join(OUT, "raw", f"{name}.png")
                open(path, "wb").write(base64.b64decode(p["inlineData"]["data"]))
                n += 1
    cost = PRICE.get(model, 0.134) * max(n, 1)   # input tokens add well under a cent
    log = os.path.join(OUT, "costs.tsv")
    new = not os.path.exists(log)
    with open(log, "a") as f:
        if new:
            f.write("time\tname\tmodel\timages\tusd_est\tusage\tprompt_file\trefs\n")
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\t{name}\t{model}\t{n}\t{cost:.3f}\t"
                f"{json.dumps(out.get('usageMetadata', {}))}\t{os.path.basename(prompt_file)}\t"
                f"{','.join(os.path.basename(r) for r in refs)}\n")
    print(path, n, f"usd~{cost:.3f}")


def finish(*srcs):
    from PIL import Image
    import plotkit as pk
    outs = []
    for letter, src in zip("abc", srcs):
        im = Image.open(src).convert("RGB")
        w, h = im.size
        th = round(w * 9 / 16)   # center-crop to exact 16:9, then scale to the blog's 1600x900
        if th <= h:
            im = im.crop((0, (h - th) // 2, w, (h - th) // 2 + th))
        else:
            tw = round(h * 16 / 9)
            im = im.crop(((w - tw) // 2, 0, (w - tw) // 2 + tw, h))
        im = im.resize((1600, 900), Image.LANCZOS)
        p = os.path.join(OUT, f"cover_{letter}.png")
        im.save(p, optimize=True)
        im.resize((400, 225), Image.LANCZOS).save(os.path.join(OUT, f"thumb400_{letter}.png"))
        outs.append(p)
    pk.contact_sheet(outs, os.path.join(OUT, "sheet.png"), cols=3, title=TITLE)
    print("\n".join(outs + [os.path.join(OUT, "sheet.png")]))


if __name__ == "__main__":
    {"gen": gen, "finish": finish}[sys.argv[1]](*sys.argv[2:])
