"""Sample telemetry windows, derive allowed facts from visible NEW events,
and retrieve style references from training-only human transcripts."""
from __future__ import annotations
import argparse, collections, json, random, re, zipfile
from pathlib import Path
from format_windows import render, render_line

TRAIN={"health_drop":300,"action":300,"critical_or_rc":150,"inputs_only":150,"silence":100}
VAL={"health_drop":35,"action":35,"critical_or_rc":20,"silence":10}
TEST={"health_drop":65,"action":65,"critical_or_rc":50,"silence":20}
STUDENT_SYSTEM=("You are an English fighting-game commentator. Give one brief natural line about important NEW "
                "events grounded in the supplied observation. Inputs and candidates are not confirmed executions; "
                "do not invent hits, causal damage, combos, positions, resources, or a winner. "
                "Return SILENCE when nothing is worth narrating.")

def rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():yield json.loads(line)
def write_rows(path, items):
    with Path(path).open("w",encoding="utf8") as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False)+"\n")

def category(w):
    types={e["type"] for e in w["new_events"]}
    if w["narrate"]:
        if not w["has_health_columns"]:return "inputs_only"
        if "rc_input" in types or any(e.get("critical") for e in w["new_events"]):return "critical_or_rc"
        if "health_drop" in types:return "health_drop"
        return "action"
    if not types & {"attack_sequence","rc_input","health_drop","health_increase_or_reset",
                    "round_end_marker","duel_marker","configuration_marker","fd_input","dash_input"}:
        return "silence"
    return "ignored"

def visible_facts(w, text):
    """Only detailed entries actually present in the student input qualify.
    No private/future or truncated facts. Each fact has the event IDs."""
    out=[]
    detail=text.split("NEW EVENTS (chronological",1)[-1].split("\nTASK:",1)[0].splitlines()
    visible=set(detail)
    def add(kind,e,**vals):
        p=e.get("player")
        refs=e.get("event_ids") or [e["event_id"]]
        out.append({"fact_id":f"F{len(out)+1}","kind":kind,"player":p,"character":w["players"].get(p),
                    "source_event_ids":refs,**vals})
    for e in w["new_events"]:
        line=render_line(e)
        if line not in visible:continue
        t=e["type"]
        if t=="attack_sequence":
            add("attack_input",e,buttons=[x["button"] for x in e["inputs"]],count=len(e["inputs"]))
            for inp,ident in zip(e["inputs"],e["event_ids"]):
                motion=[c for c in inp["candidates"] if c["pattern"] in ("motion_pattern","charge_pattern")]
                options=motion or [c for c in inp["candidates"] if c["pattern"]!="air_state_unknown"] or inp["candidates"]
                unique={}
                for c in options:unique.setdefault(c["name"],c)
                for c in list(unique.values())[:2]:
                    ev={"player":e["player"],"event_ids":[ident]}
                    add("move_candidate",ev,move=c["name"],command=c["input"],pattern=c["pattern"],
                        requirements=c.get("requirements",[]),execution_confirmed=False)
        elif t in ("rc_input","fd_input","dash_input"):
            add(t,e,execution_confirmed=False)
        elif t=="health_drop":
            add(t,e,before=e["before"],after=e["after"],end_state=w["health_after"].get(e["player"]),source_of_damage="unknown")
        elif t=="health_observation" and e["after"]!="unknown":
            add(t,e,after=e["after"],end_state=w["health_after"].get(e["player"]))
        elif t=="round_end_marker":
            add(t,e,certainty="approximate_audio_marker",winner="unknown")
        elif t=="duel_marker":
            add(t,e,certainty="logger_marker")
    return out

def style_rows(path):
    p=Path(path)
    if p.suffix==".zip":
        with zipfile.ZipFile(p) as z:
            n=next(n for n in z.namelist() if n.endswith("style_windows.jsonl"))
            data=[json.loads(l) for l in z.read(n).splitlines() if l.strip()]
    else:data=list(rows(p))
    # Short sentence fragments; only training sources. No application of their facts.
    records=[]
    for r in data:
        if r.get("split")!="train" or not set(r.get("labels",[])) & {"action","damage","critical_health","reaction","round_end"}:continue
        candidates=re.split(r"(?<=[.!?])\s+",r["text"])
        for i,t in enumerate(candidates):
            t=t.strip()
            if 6<=len(t.split())<=20 and not re.search(r"\[.+?\]|https?://",t):
                records.append({"source":f'{r["match_id"]}:{r["start_seconds"]}:{i}',"match_id":r["match_id"],
                                "labels":r["labels"],"text":t})
    if not records:raise ValueError("No eligible train style excerpts")
    return records

def style_retrieve(pool,cat,rng):
    label={"health_drop":"damage","critical_or_rc":"critical_health","action":"action","inputs_only":"action"}.get(cat,"reaction")
    choices=[s for s in pool if label in s["labels"]]
    if len(choices)<10 and label=="critical_health":choices=[s for s in pool if "damage" in s["labels"]]
    if not choices:choices=pool
    a=rng.choice(choices)
    # Differing source match when possible. Secondary example may be reactive.
    second=[s for s in pool if s["match_id"]!=a["match_id"] and "reaction" in s["labels"]]
    return [a,rng.choice(second or pool)]

def sample_grouped(items,n,rng,used_counts):
    """Capture-balanced sampling without replacement. Quotas are mutually exclusive."""
    g=collections.defaultdict(list)
    for x in items:g[x["capture_id"]].append(x)
    for v in g.values():rng.shuffle(v)
    take=[]
    while len(take)<n and g:
        keys=list(g);rng.shuffle(keys);keys.sort(key=lambda x:used_counts[x])
        for k in keys:
            if len(take)>=n:break
            take.append(g[k].pop());used_counts[k]+=1
            if not g[k]:del g[k]
    if len(take)!=n:raise ValueError(f"Quota {n} unavailable, found {len(take)}")
    return take

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",required=True);p.add_argument("--windows",required=True);p.add_argument("--style",required=True)
    p.add_argument("--out",default="data");p.add_argument("--seed",type=int,default=42);a=p.parse_args()
    rng=random.Random(a.seed)
    source={}
    for r in rows(a.inputs):
        if r["window_id"] in source:raise ValueError("duplicate window_id")
        source[r["window_id"]]=r
    categories=collections.defaultdict(list);seen=set();seen_windows=set();groups=collections.defaultdict(set)
    for w in rows(a.windows):
        wid=w["window_id"];cat=category(w);sp=w["split"]
        if wid in seen_windows:raise ValueError("duplicate structured window_id")
        seen_windows.add(wid);groups[w["capture_id"]].add(sp)
        if w["narrate"]:
            r=source[wid]
            if r["capture_id"]!=w["capture_id"] or r["split"]!=sp or r["new_event_ids"]!=w["new_event_ids"]:raise ValueError(f"misaligned {wid}")
            if r["model_input"]!=render(w):raise ValueError(f"format mismatch {wid}; use matching formatter/windows")
            seen.add(wid)
        elif cat=="silence":
            r={"window_id":wid,"capture_id":w["capture_id"],"split":sp,"model_input":render(w),"new_event_ids":w["new_event_ids"]}
        else:continue
        facts=visible_facts(w,r["model_input"])
        if cat!="silence" and not facts:continue
        categories[sp,cat].append({**r,"category":cat,"players":w["players"],"facts":facts,
                                   "focus_s":w["focus_s"],"has_health_columns":w["has_health_columns"]})
    if seen!=set(source):raise ValueError("Some input rows not paired to relevant windows")
    if any(len(v)!=1 for v in groups.values()):raise ValueError("capture leakage")
    pool=style_rows(a.style)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    plan=[];test=[]
    for split,quota in [("train",TRAIN),("validation",VAL),("test",TEST)]:
        subset=[];counts=collections.Counter()
        for cat,n in quota.items():
            selected=sample_grouped(categories[split,cat],n,rng,counts)
            for r in selected:
                if split!="test":
                    r["style_examples"]=[] if cat=="silence" else style_retrieve(pool,cat,rng)
                subset.append(r)
        rng.shuffle(subset)
        if split=="test":
            # held out targets NOT generated. Retain evidence in separate test rows for evaluation.
            test=subset
        else:plan+=subset
    assert len({r["window_id"] for r in plan+test})==len(plan)+len(test)
    write_rows(out/"dataset_plan.jsonl",plan);write_rows(out/"test_inputs.jsonl",test)
    report={"seed":a.seed,"input_rows":len(source),"eligible_style_fragments":len(pool),
            "available_by_split_category":{f"{s}/{c}":len(v) for (s,c),v in sorted(categories.items())},
            "selected_by_split_category":dict(collections.Counter(f'{r["split"]}/{r["category"]}' for r in plan+test)),
            "distinct_captures_by_split":{s:len({r["capture_id"] for r in plan+test if r["split"]==s}) for s in ("train","validation","test")}}
    (out/"selection_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
