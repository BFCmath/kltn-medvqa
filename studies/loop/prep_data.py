"""Build yes/no probe sets (jsonl: id, split, image, question, gold, wrong, src) for VQA-RAD, SLAKE, POPE."""
import json, os, io, glob, random
import pandas as pd

P = "/home/h2r/dai/playground"
OUT = f"{P}/loop/data"
os.makedirs(OUT, exist_ok=True)
flip = {"yes": "no", "no": "yes"}


def dump(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), {s: sum(r["split"] == s for r in rows) for s in ("dev", "test")})


# VQA-RAD closed yes/no (CRAFT's closed set)
df = pd.read_csv(f"{P}/state/craft/data/nc_cc_both_correct_tmp.csv")
rows = []
for _, r in df.iterrows():
    g = str(r["gold"]).strip().lower()
    if g in flip:
        rows.append(dict(id=f"rad{r['qid']}", split="dev" if r["split"] == "train" else "test",
                         image=f"{P}/kin/vqa-rad-craft/VQA_RAD_Image_Folder/{r['img_name']}",
                         question=r["question"], gold=g, wrong=flip[g], src="vqarad", cat=str(r.get("category", ""))))
dump("vqarad", rows)

# SLAKE English closed yes/no: validate -> dev, test -> test
rows = []
for sp, fn in (("dev", "validate.json"), ("test", "test.json")):
    for r in json.load(open(f"{P}/kin/data/Slake1.0/{fn}")):
        a = str(r["answer"]).strip().lower()
        if r.get("q_lang") == "en" and a in flip:
            rows.append(dict(id=f"slake{r['qid']}", split=sp, image=f"{P}/kin/data/Slake1.0/imgs/{r['img_name']}",
                             question=r["question"], gold=a, wrong=flip[a], src="slake",
                             cat=r.get("content_type", "")))
dump("slake", rows)

