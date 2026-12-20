"""Create a new knowledge ZIP from the original character ZIP and Ragna JSON.
Original archives are not modified. Only normalize unambiguous normal placeholders.
"""
import argparse, json, re, zipfile, hashlib
from pathlib import Path

def merge(base, ragna, out):
    base,ragna,out=map(Path,(base,ragna,out))
    if out.resolve() in (base.resolve(),ragna.resolve()):
        raise ValueError("Choose a new output path")
    doc=json.loads(ragna.read_text(encoding="utf-8-sig"))
    if doc.get("character","").casefold()!="ragna" or not isinstance(doc.get("moves"),list):
        raise ValueError("Expected Ragna character JSON with moves")
    fixes=[]
    for move in doc["moves"]:
        if move.get("category")=="normal" and move.get("name","").upper()=="HEADING" and re.fullmatch(r"(?:j\.|c\.|f\.|[1-9])[PKSHD]",str(move.get("input",""))):
            fixes.append({"original_name":move["name"],"normalized_name":move["input"],"input":move["input"]})
            move["name"]=move["input"]
    out.parent.mkdir(parents=True,exist_ok=True)
    characters=set()
    with zipfile.ZipFile(base) as z, zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as w:
        for n in sorted(z.namelist()):
            if not n.endswith(".json"):continue
            data=z.read(n);d=json.loads(data)
            if "character" not in d or "moves" not in d:continue
            if d["character"].casefold()=="ragna":continue
            characters.add(d["character"]);w.writestr(n,data)
        w.writestr("ggst_rag/ragna.json",json.dumps(doc,ensure_ascii=False,indent=2)+"\n")
    characters.add(doc["character"])
    audit={"characters":len(characters),"ragna_move_records":len(doc["moves"]),"normalizations":fixes,
           "base_sha256":hashlib.sha256(base.read_bytes()).hexdigest(),"ragna_source_sha256":hashlib.sha256(ragna.read_bytes()).hexdigest()}
    out.with_suffix(".audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base",required=True);p.add_argument("--ragna",required=True);p.add_argument("--out",required=True);a=p.parse_args();merge(a.base,a.ragna,a.out)
