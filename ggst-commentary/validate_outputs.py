"""Integrity checks over the actual processed artifact, no semantic gold labels."""
import argparse, collections,json
from pathlib import Path
from process_telemetry import Knowledge,key

def read(p):
    with p.open(encoding="utf8") as f:
        for line in f:yield json.loads(line)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--knowledge",required=True);a=p.parse_args()
    d=Path(a.data);kb=Knowledge(a.knowledge)
    matches=json.loads((d/"captures.json").read_text());mid={m["capture_id"]:m for m in matches}
    assert len(mid)==len(matches)
    groups=collections.defaultdict(set)
    for m in matches:groups[m["group"]].add(m["split"])
    assert all(len(v)==1 for v in groups.values())
    events={}
    for e in read(d/"events.jsonl"):
        ident=e["event_id"];assert ident not in events;events[ident]=e
        if e["type"]=="attack_input":
            assert e["execution_confirmed"] is False
            c=mid[e["capture_id"]]["players"][e["player"]]
            permitted={v["move_id"] for _,_,_,v in kb.patterns[key(c)]}
            assert all(v["move_id"] in permitted for v in e["move_candidates"])
    focus=set();winning=set();windows=0;selected=0;counts=collections.Counter()
    for w in read(d/"event_windows.jsonl"):
        windows+=1;assert w["split"]==mid[w["capture_id"]]["split"]
        for ident in w["new_event_ids"]:
            assert ident in events and ident not in focus
            e=events[ident];assert e["capture_id"]==w["capture_id"]
            assert w["focus_s"][0]-1e-6<=e["timestamp_s"]<=w["focus_s"][1]+1e-6
            focus.add(ident)
        for e in w["context_events"]:
            for ident in e.get("event_ids",[e.get("event_id")]):
                assert ident in events and ident not in w["new_event_ids"]
                assert events[ident]["timestamp_s"]<=w["focus_s"][0]+1e-6
        if not w["has_health_columns"]:
            assert all(x=="unknown" for x in w["health_before"].values())
            assert all(x=="unknown" for x in w["health_after"].values())
        if w["narrate"]:
            winning.add(w["window_id"]);selected+=1
            counts["selected_with_health_columns" if w["has_health_columns"] else "selected_inputs_only"]+=1
            counts["selected_health_drop"]+=any(e["type"]=="health_drop" for e in w["new_events"])
    assert focus==set(events)
    selected_ids={w["window_id"] for w in read(d/"narration_windows.jsonl")}
    assert selected_ids==winning
    formatted=0;max_chars=0
    for row in read(d/"model_inputs.jsonl"):
        assert row["window_id"] in winning;winning.remove(row["window_id"]);formatted+=1;max_chars=max(max_chars,len(row["model_input"]))
    assert not winning
    report={"captures":len(matches),"unique_events":len(events),"windows":windows,"selected":selected,
            "formatted":formatted,"max_model_input_chars":max_chars,"app_run_group_count":len(groups),"integrity":"passed",**counts}
    (d/"validation_report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
