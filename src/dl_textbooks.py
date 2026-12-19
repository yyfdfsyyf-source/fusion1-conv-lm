"""Download People's Education Press (人教版) textbooks + curriculum standards,
extract clean text with pdftotext. Knowledge-dense, simple language, ideal for a
small LM. Skips other publishers to avoid near-duplicate content.
"""
import json, os, re, subprocess, sys, time, urllib.request, urllib.parse

BASE = "https://hf-mirror.com/datasets/RainPPR/china-textbook/resolve/main/"
OUT = "/workspace/fusion1/data/raw_new/pretrain/textbook_txt"
PDFCACHE = "/workspace/fusion1/data/raw_new/pretrain/_pdf"
os.makedirs(OUT, exist_ok=True)
os.makedirs(PDFCACHE, exist_ok=True)

# api file list
req = urllib.request.Request("https://hf-mirror.com/api/datasets/RainPPR/china-textbook",
                             headers={"User-Agent": "Mozilla/5.0"})
d = json.load(urllib.request.urlopen(req, timeout=30))
files = [x["rfilename"] for x in d["siblings"] if x["rfilename"].endswith(".pdf")]

# keep: 人教版 (prefer 2022 > 2011), and all 课程标准 (definitions, dense)
sel = []
by_subj = {}
for f in files:
    parts = f.split("/")
    subj = parts[0]
    rel = "/".join(parts[1:])
    if "课程标准" in subj or "课程方案" in subj:
        sel.append(f)
        continue
    if len(parts) < 3:
        continue
    ver = parts[1]  # 人教版2022 etc
    if not ver.startswith("人教版"):
        continue
    by_subj.setdefault(subj, []).append((ver, f))

for subj, lst in by_subj.items():
    # best version per subject: 2022 > 2011
    lst.sort(key=lambda x: (("2022" in x[0]) * 2 + ("2011" in x[0]) * 1, x[0]), reverse=True)
    best_ver = lst[0][0]
    for ver, f in lst:
        if ver == best_ver:
            sel.append(f)

sel = sorted(set(sel))
print(f"[select] {len(sel)} PDFs (人教版 latest + 课程标准)", flush=True)
for f in sel:
    print("   ", f, flush=True)

meta = []
for i, f in enumerate(sel):
    outname = re.sub(r"[^\w\u4e00-\u9fff]+", "_", f[:-4]) + ".txt"
    outpath = os.path.join(OUT, outname)
    if os.path.exists(outpath) and os.path.getsize(outpath) > 2000:
        print(f"[{i+1}/{len(sel)}] skip(exist) {outname}", flush=True)
        meta.append({"src": f, "txt": outname, "bytes": os.path.getsize(outpath)})
        continue
    url = BASE + urllib.parse.quote(f)
    pdfpath = os.path.join(PDFCACHE, outname + ".pdf")
    ok = False
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, pdfpath)
            if os.path.getsize(pdfpath) > 10000:
                ok = True
                break
        except Exception as e:
            print(f"   dl retry {attempt}: {str(e)[:60]}", flush=True)
            time.sleep(2)
    if not ok:
        print(f"[{i+1}/{len(sel)}] FAIL dl {f}", flush=True)
        continue
    # extract text (suppress harmless "insufficient arguments" stderr)
    r = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", pdfpath, outpath],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or not os.path.exists(outpath):
        print(f"[{i+1}/{len(sel)}] FAIL extract {f}", flush=True)
        continue
    sz = os.path.getsize(outpath)
    print(f"[{i+1}/{len(sel)}] ok {outname} pdf={os.path.getsize(pdfpath)//1024}K txt={sz//1024}K", flush=True)
    meta.append({"src": f, "txt": outname, "bytes": sz})
    os.remove(pdfpath)  # save disk

json.dump(meta, open(os.path.join(OUT, "_meta.json"), "w"), ensure_ascii=False, indent=1)
print(f"[done] {len(meta)} texts, {sum(m['bytes'] for m in meta)//1024//1024}MB", flush=True)
