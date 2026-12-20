"""Render selected event windows compactly for the future teacher/student LLM.
Do not train on this file as a target: it contains inputs only.
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path

def short_id(s):return s.rsplit(":",1)[-1]

def summarize(events):
    counts=collections.Counter()
    for e in events:
        if e["type"]=="attack_sequence":counts[(e["player"],"attack presses")]+=len(e["inputs"])
        else:counts[(e.get("player","match"),e["type"])]+=1
    return "; ".join(f"{p} {t}={n}" for (p,t),n in sorted(counts.items())) or "none"

def render_line(e):
    p=e.get("player","match")
    typ=e["type"]
    if typ=="attack_sequence":
        desc=[]
        for i in e["inputs"]:
            motion=[c for c in i["candidates"] if c["pattern"] in ("motion_pattern","charge_pattern")]
            options=motion or [c for c in i["candidates"] if c["pattern"]!="air_state_unknown"] or i["candidates"]
            # Limit to two named options, preserve indication of alternatives.
            names=list(dict.fromkeys(c["name"] for c in options))
            conditioned={c["name"] for c in options if any("Blood Kain" in r for r in c.get("requirements",[]))}
            names=[n+(" [Blood Kain state unknown]" if n in conditioned else "") for n in names]
            shown=" / ".join(names[:2])
            more=i["candidate_count"]>min(2,len(names)) # never declare a unique move
            desc.append(f'abs {i["absolute_direction"]}+{i["button"]}'+(f' (possible {shown}'+("; alternatives exist" if more else "")+")" if shown else ""))
        ids=",".join(short_id(x) for x in e["event_ids"])
        return f'{e["start_s"]:.2f}-{e["end_s"]:.2f}s [{ids}] {p}: inputs '+ "; ".join(desc)+". Execution unconfirmed."
    ident=short_id(e["event_id"]);base=f'{e["timestamp_s"]:.2f}s [{ident}] {p}: '
    if typ=="health_drop":
        return base+f'detected health state {e["before"]} -> {e["after"]}; source of damage unknown.'
    if typ=="health_increase_or_reset":
        return base+f'health state {e["before"]} -> {e["after"]}; possible reset/reclassification, do not call it healing.'
    if typ in ("health_observation","health_unknown"):
        return base+f'health observation now {e["after"]}.'
    if typ=="round_end_marker":
        return base+"approximate round-end audio marker; winner unknown."
    if typ=="duel_marker":
        return base+"Duel marker (logger, possibly incomplete)."
    if typ in ("rc_input","fd_input","dash_input"):
        return base+{"rc_input":"RC button input","fd_input":"FD button input","dash_input":"dash button input"}[typ]+"; execution unconfirmed."
    return base+typ

def render(w, max_chars=3200):
    before=w["health_before"];after=w["health_after"]; lineup=w["players"]
    hdr=(f'PLAYERS: p1={lineup["p1"]}; p2={lineup["p2"]}\n'
         f'ROUND LABEL (unverified completeness): {w["round_label"]}\n'
         f'FOCUS: {w["focus_s"][0]:.2f}-{w["focus_s"][1]:.2f}s\n'
         f'HEALTH BEFORE: p1={before["p1"]}; p2={before["p2"]}\n'
         f'HEALTH AFTER: p1={after["p1"]}; p2={after["p2"]}\n'
         f'PRECEDING CONTEXT (do not narrate again): {summarize(w["context_events"])}\n'
         f'NEW EVENTS SUMMARY: {summarize(w["new_events"])}\n'
         'NEW EVENTS (chronological, only observed inputs and categorical life):\n')
    instructions=("\nTASK: Generate one or two concise English commentary sentences about relevant NEW events. "
                  "Inputs and candidate moves are not confirmed executions. No confirmed hit, combo, block, "
                  "counter hit, position, winner, numerical damage or causal attribution. "
                  "Unknown life, airborne status, resources and install state are not evidence. If no supported highlight, return SILENCE.")
    entries=[(i,render_line(e),0 if e["type"] in ("health_drop","round_end_marker","health_increase_or_reset","health_unknown","rc_input") else 1 if e["type"]=="attack_sequence" else 2) for i,e in enumerate(w["new_events"])]
    used=len(hdr)+len(instructions)+80; retained={}
    for i,line,priority in sorted(entries,key=lambda x:(x[2],x[0])):
        if used+len(line)+1<=max_chars:
            retained[i]=line;used+=len(line)+1
    omitted=len(entries)-len(retained)
    body="\n".join(retained[i] for i in sorted(retained))
    if omitted:body+=f"\n{omitted} detailed entries omitted; use summary only, do not infer missing events."
    return hdr+body+instructions

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",required=True);p.add_argument("--out",required=True);p.add_argument("--max-chars",type=int,default=3200)
    a=p.parse_args()
    with Path(a.input).open(encoding="utf8") as f,Path(a.out).open("w",encoding="utf8") as o:
        for line in f:
            w=json.loads(line)
            if not w["narrate"]:continue
            row={"window_id":w["window_id"],"capture_id":w["capture_id"],"split":w["split"],"new_event_ids":w["new_event_ids"],"model_input":render(w,a.max_chars)}
            o.write(json.dumps(row,ensure_ascii=False)+"\n")
if __name__=="__main__":main()
