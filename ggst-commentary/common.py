"""Shared data and prompt functions for the matched experiment."""
import json, hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
MODEL="Qwen/Qwen2.5-1.5B-Instruct"

def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]
def write_jsonl(path, items):
    with Path(path).open("w",encoding="utf-8") as f:
        for r in items: f.write(json.dumps(r,ensure_ascii=False)+"\n")
def write_json(path,r):
    Path(path).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(data=DATA):
    data=Path(data)
    train=read_jsonl(data/"train.jsonl")
    val=read_jsonl(data/"validation.jsonl")
    test=read_jsonl(data/"test_inputs.jsonl")
    ti=read_jsonl(data/"train_index.jsonl")
    vi=read_jsonl(data/"validation_index.jsonl")
    if not train or not val or not test or len(train)!=len(ti) or len(val)!=len(vi):raise ValueError("invalid dataset size")
    systems=set()
    for r in train+val:
        msgs=r["messages"]
        if [m["role"] for m in msgs]!=["system","user","assistant"] or any(not isinstance(m["content"],str) or not m["content"].strip() for m in msgs):
            raise ValueError("invalid training message")
        systems.add(msgs[0]["content"])
    if len(systems)!=1:raise ValueError("inconsistent system prompt")
    all_ids=[r["window_id"] for r in ti+vi+test]
    if len(set(all_ids))!=len(all_ids):raise ValueError("duplicate windows")
    groups=[{r["capture_id"] for r in x} for x in (ti,vi,test)]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):raise ValueError("capture leakage")
    if any(r["split"]!="test" for r in test):raise ValueError("test split mismatch")
    return train,val,test,systems.pop()

def encode_example(tok,messages,max_length):
    # Exact template prefix. Never silently truncate observations or assistant targets.
    prefix=tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True)
    whole=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
    if whole[:len(prefix)]!=prefix:raise ValueError("template token prefix mismatch; verify tokenizer")
    if len(whole)<=len(prefix):raise ValueError("empty target")
    if len(whole)>max_length:raise ValueError(f"example has {len(whole)} tokens (limit {max_length}); raise --max-length")
    labels=[-100]*len(prefix)+whole[len(prefix):]
    return {"input_ids":whole,"attention_mask":[1]*len(whole),"labels":labels}

def pad_records(features,pad_id):
    width=max(len(x["input_ids"]) for x in features)
    out={"input_ids":[],"attention_mask":[],"labels":[]}
    for x in features:
        n=width-len(x["input_ids"])
        out["input_ids"].append(x["input_ids"]+[pad_id]*n)
        out["attention_mask"].append(x["attention_mask"]+[0]*n)
        out["labels"].append(x["labels"]+[-100]*n)
    return out
