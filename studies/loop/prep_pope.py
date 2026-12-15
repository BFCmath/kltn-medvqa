"""POPE probe set only (see prep_data.py)."""
import json, os, glob
import pandas as pd
P = "/home/h2r/dai/playground"
OUT = f"{P}/loop/data"
os.makedirs(OUT, exist_ok=True)
flip = {"yes": "no", "no": "yes"}
def dump(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows))
# POPE (COCO): images saved once; per category alternate dev/test
rows = []
imgdir = f"{P}/kin/data/pope_imgs"
os.makedirs(imgdir, exist_ok=True)
files = sorted(glob.glob(f"{P}/kin/data/pope/data/*.parquet"))
k = 0
for fn in files:
    d = pd.read_parquet(fn)
    for _, r in d.iterrows():
        ip = f"{imgdir}/{r['image_source']}.jpg"
        if not os.path.exists(ip):
            with open(ip, "wb") as f:
                f.write(r["image"]["bytes"])
        a = str(r["answer"]).strip().lower()
        rows.append(dict(id=f"pope{r['question_id']}_{r['category']}", split="dev" if (k // 2) % 2 == 0 else "test",
                         image=ip, question=r["question"], gold=a, wrong=flip[a], src="pope", cat=r["category"]))
        k += 1
dump("pope", rows)
