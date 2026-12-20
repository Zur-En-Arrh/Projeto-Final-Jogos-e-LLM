"""GGST input-log/2 -> auditable events and compact temporal windows.
Python 3.10+, pandas, numpy. No API or GPU required.
"""
from __future__ import annotations
import argparse, bisect, collections, hashlib, io, json, math, re, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd

BUTTONS = ("P","K","S","HS","D","RC","FD","DASH")
DIRS = ("LEFT","RIGHT","UP","DOWN")
RANK = {"empty":0,"low":1,"medium":2,"full":3}
MIRROR = str.maketrans("134679","316497") # 1<->3, 4<->6, 7<->9
UNKNOWN = "unknown"

def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("♯","#"))
def flip(directions):
    return directions.translate(MIRROR)
def stamp(t):
    return round(float(t),6)
def dump_line(f, obj):
    f.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")

class Knowledge:
    """Compile supported single-button patterns, keeping original source strings.
    No automatic recognition of follow-ups, release commands, or arbitrary syntax.
    """
    def __init__(self, path):
        self.characters = {}
        self.patterns = collections.defaultdict(list)
        self.skipped = collections.Counter()
        self.skipped_details = []
        self.compiled_moves = collections.defaultdict(set)
        path = Path(path)
        if path.is_dir():
            docs = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(path.rglob("*.json"))]
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                docs = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json")]
        else:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            docs = list(raw["characters"].values()) if "characters" in raw else [raw]
        for doc in docs:
            if "character" not in doc or "moves" not in doc:
                continue
            char = key(doc["character"])
            self.characters[char] = doc["character"]
            for i,m in enumerate(doc["moves"]):
                # alternatives such as 236P / K / S / H
                raw = str(m.get("input") or "")
                # Ragna's follow-ups/automatic techniques need states unavailable in telemetry.
                # Preserve their JSON, but never emit a candidate on a bare H/S input.
                if char=="ragna" and m["name"].casefold() in {
                    "follow-up attack (hell's fang)", "rising kick", "uppercut", "axe kick",
                    "follow-up attack (nightmare edge)", "black onslaught"
                }:
                    self.skipped[char]+=1
                    self.skipped_details.append({"character":doc["character"],"move":m["name"],"input":raw,"reason":"conditional_followup_or_automatic"})
                    continue
                previous = None
                for part in re.split(r"\s+(?:or|/)\s+|\s*/\s*", raw):
                    part = part.strip()
                    if re.fullmatch("[PKSHD]",part) and previous:
                        part = previous + part
                    # preserve first command of an explicit chain, not its follow-ups
                    part = part.split(">")[0].strip()
                    match = re.fullmatch(r"((?:j\.|c\.|f\.)?)(\[[1-9]\][1-9]|[1-9]*)([PKSHD])",part)
                    if not match or m["name"].lower().startswith("note "):
                        self.skipped[char]+=1
                        self.skipped_details.append({"character":doc["character"],"move":m["name"],"input":part,"reason":"unsupported_syntax"})
                        continue
                    prefix, digits, button = match.groups()
                    if not digits and not prefix:
                        self.skipped[char]+=1
                        self.skipped_details.append({"character":doc["character"],"move":m["name"],"input":part,"reason":"missing_direction_or_state"})
                        continue
                    previous = prefix + digits
                    name=m["name"]
                    if m.get("category")=="normal" and name.upper()=="HEADING":
                        name=part
                    requirements=[]
                    if prefix=="j.":requirements.append("airborne_state_unverified")
                    if prefix in ("c.","f."):requirements.append("proximity_unverified")
                    if char=="ragna" and name=="Devoured by Darkness":
                        requirements.append("Blood Kain state unverified")
                    if m.get("category")=="overdrive":
                        requirements.append("Tension/resource state unverified")
                    item = {"move_id":f"{char}:{i}", "name":name, "input":part,
                            "category":m.get("category","unknown"),"source_input":raw,
                            "requirements":requirements}
                    self.patterns[char].append((prefix,digits,button,item))
                    self.compiled_moves[char].add(i)

    def contains(self, character):
        return key(character) in self.characters

    def match(self, character, button, history, now, min_charge=0.5, max_motion=0.75):
        """history: [(direction, start, end)], last segment includes press time.
        Commands use physical numpad with right=6; try both mirrors.
        Match suffix exactly, not arbitrary subsequences; short neutral gaps allowed.
        """
        char = key(character); result = {}
        if char not in self.characters or not history: return []
        cur = history[-1][0]
        if cur == "?": return []
        for prefix,digits,b,item in self.patterns[char]:
            if b != button: continue
            orientations = []
            for orientation in ("right","left"):
                h = [(d if orientation=="right" else flip(d),s,e) for d,s,e in history]
                current = h[-1][0]
                kind = None
                if digits.startswith("["):
                    # Charge direction and release direction must be adjacent
                    # (one short neutral segment allowed).
                    prev = h[:-1]
                    if prev and prev[-1][0]=="5" and prev[-1][2]-prev[-1][1]<=0.15:
                        prev=prev[:-1]
                    if current==digits[-1] and prev and prev[-1][0]==digits[1] and prev[-1][2]-prev[-1][1]>=min_charge and now-h[-1][1]<=0.2:
                        kind="charge_pattern"
                elif len(digits)>1:
                    if current!=digits[-1]: continue
                    last=[]
                    for d,s,e in reversed(h):
                        if d=="?" or now-e > max_motion:break
                        if d=="5":
                            if e-s>0.15:break
                            continue
                        last.append((d,s,e))
                        if len(last)==len(digits):break
                    if "".join(x[0] for x in reversed(last))==digits and now-last[-1][1]<=max_motion:
                        kind="motion_pattern"
                elif digits:
                    if current==digits:kind="direction_button"
                    elif digits=="2" and current in ("1","3") and item["category"]=="normal":kind="down_component"
                elif prefix in ("c.","f."):
                    if current=="5":kind="proximity_unknown"
                elif prefix=="j.":
                    # Air normals possible regardless of current direction.
                    kind="air_state_unknown"
                if kind:orientations.append((orientation,kind))
            if orientations:
                ident=(item["move_id"],item["input"])
                result[ident]={**item,"pattern":orientations[0][1],"possible_facings":[x[0] for x in orientations]}
        return sorted(result.values(),key=lambda x:(x["pattern"] not in ("motion_pattern","charge_pattern"),x["name"],x["input"]))

def physical_direction(l,r,u,d):
    if l and r or u and d:return "?"
    return str(5+int(r)-int(l)+3*(int(u)-int(d)))

def ranges_from_changes(a):
    starts=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1]
    return list(zip(starts,np.r_[starts[1:],len(a)]))

def state_series(t, raw, valid, sample, confirm=0.15):
    """Causal additional guard over logger-confirmed categorical states.
    Initialize after persistence; reset across unknown/stale gaps. Never turn
    a missing->known transition into a damage event. Output state changes.
    """
    changes=[]; stable=UNKNOWN; pending=None; since=0.; count=0; last_sample=None
    # Check each change of sample/state/validity, not every repeated 250 Hz row.
    different=np.r_[True,(sample[1:]!=sample[:-1]) | (raw[1:]!=raw[:-1]) | (valid[1:]!=valid[:-1])]
    for i in np.flatnonzero(different):
        now=float(t[i]); observed=str(raw[i]) if valid[i] and raw[i] in RANK else UNKNOWN
        if observed==UNKNOWN:
            if stable!=UNKNOWN:
                changes.append((now,stable,UNKNOWN));stable=UNKNOWN
            pending=None;count=0;last_sample=None;continue
        # Sample gap: discard continuity.
        if last_sample is not None and sample[i]-last_sample>0.2:
            if stable!=UNKNOWN:
                changes.append((now,stable,UNKNOWN));stable=UNKNOWN
            pending=None;count=0
        is_new=last_sample is None or sample[i]!=last_sample
        last_sample=sample[i]
        if observed==stable:
            pending=None;count=0;continue
        if observed!=pending:
            pending=observed;since=now;count=1
        elif is_new:count+=1
        if now-since>=confirm and count>=3:
            changes.append((now,stable,observed));stable=observed;pending=None;count=0
    return changes

def build_events(df, meta, knowledge, cid, motion_s=.75, charge_s=.5, health_confirm=.15):
    """Return round-local blocks. Round number is a logger label, not truth."""
    blocks=[]
    t=df["Timestamp"].to_numpy(float)
    rounds=df["Round"].to_numpy(int)
    has_health="health_validity" in df and all(c in df for c in ("p1_health_state","p2_health_state","health_sample_timestamp_s","health_sample_age_ms"))
    people={p:meta["players"][p]["character"] for p in ("p1","p2")}
    counter=0
    for bi,(lo,hi) in enumerate(ranges_from_changes(rounds)):
        frame=df.iloc[lo:hi]; ts=t[lo:hi]; round_no=int(rounds[lo])
        start=max(0.,float(ts[0]));end=float(ts[-1])+1e-6
        events=[];states={p:[] for p in people}
        def add(now, typ, **kw):
            events.append({"timestamp_s":stamp(now),"type":typ,**kw})
        # Markers in the CSV, not deduced from health.
        for idx,tokenstr in enumerate(frame["Evento"].to_numpy(str)):
            if not tokenstr:continue
            for token in tokenstr.split(";"):
                if token.startswith("duel:"):
                    add(ts[idx],"duel_marker",evidence="logger_marker",marker=token)
                elif token.startswith("round_end:"):
                    add(ts[idx],"round_end_marker",evidence="approximate_audio_marker",marker=token)
                elif token.startswith(("character:","mapping:")):
                    add(ts[idx],"configuration_marker",evidence="logger_marker",marker=token)
        # Actual data contains no mid-capture character changes; fail rather than
        # silently use wrong knowledge if input changes in future.
        if any(meta["players"][p].get("character_changes") or meta["players"][p].get("mapping_changes") for p in people):
            raise ValueError("Mid-capture character/mapping change unsupported; split capture first.")
        # Clock gaps prevent use of stale direction history.
        gap=np.r_[False,np.diff(ts)>.1]
        ended=[e["timestamp_s"] for e in events if e["type"]=="round_end_marker"]
        duel=[e["timestamp_s"] for e in events if e["type"]=="duel_marker"]
        fight_start=start
        for r in meta.get("rounds",[]):
            if r.get("round")==round_no and abs(float(r.get("start_s",start))-start)<1:
                fight_start=max(start,float(r.get("fight_start_s",start)));break
        phase_ends=sorted((x,"end") for x in ended)+sorted((x,"start") for x in duel)
        phase_ends.sort()
        def in_play(now):
            # Only exclude explicitly marked transition intervals.
            if now<fight_start:return False
            phase="start"
            for v,which in phase_ends:
                if v>now:break
                phase=which
            return phase=="start"
        for p,suffix in (("p1","J1"),("p2","J2")):
            active=[np.isin(frame[b+suffix].to_numpy(),[1,2]) for b in DIRS]
            l,r,u,d=[a.astype(int) for a in active]
            nums=(5+r-l+3*(u-d)).astype(str)
            nums[(l&r).astype(bool)|(u&d).astype(bool)]="?"
            # Add cut at input data gaps even if direction remained identical.
            cuts=np.r_[0,np.flatnonzero((nums[1:]!=nums[:-1])|gap[1:])+1]
            stops=np.r_[cuts[1:],len(ts)]
            for b in BUTTONS:
                for idx in np.flatnonzero(frame[b+suffix].to_numpy()==1):
                    now=float(ts[idx])
                    if not in_play(now):continue
                    if b in ("RC","FD","DASH"):
                        add(now,b.lower()+"_input",player=p,evidence="observed_input");continue
                    j=int(np.searchsorted(cuts,idx,side="right")-1); hist=[]
                    while j>=0:
                        st=int(cuts[j]); en=int(stops[j])
                        finish=now if en>idx else float(ts[en])
                        if now-finish>max(motion_s,charge_s)+.3:break
                        hist.append((str(nums[st]),float(ts[st]),finish))
                        if gap[st] or st==0:break
                        j-=1
                    hist.reverse()
                    # Direction held before inferred fight start cannot be a verified motion.
                    hist=[(a,max(s,fight_start),e) for a,s,e in hist if e>=fight_start]
                    button="H" if b=="HS" else b
                    candidates=knowledge.match(people[p],button,hist,now,charge_s,motion_s)
                    add(now,"attack_input",player=p,evidence="observed_input",button=button,
                        absolute_direction=str(nums[idx]),direction_history=[{"dir":x,"start_s":stamp(y),"end_s":stamp(z)} for x,y,z in hist],
                        move_candidates=candidates,execution_confirmed=False)
            if has_health:
                raw=frame[p+"_health_state"].to_numpy(str)
                sample=pd.to_numeric(frame["health_sample_timestamp_s"],errors="coerce").to_numpy(float)
                age=pd.to_numeric(frame["health_sample_age_ms"],errors="coerce").to_numpy(float)
                valid=(frame["health_validity"].to_numpy(str)=="ok") & np.isfinite(sample) & (age>=0)&(age<=200) & (sample<=ts+1e-5)
                valid &= np.array([in_play(v) for v in ts])
                # Invalid samples use a shared sentinel to avoid processing duplicated NaNs.
                sample=np.where(valid,sample,-1.)
                changes=state_series(ts,raw,valid,sample,health_confirm)
                states[p]=[(stamp(now),new) for now,old,new in changes]
                for now,old,new in changes:
                    if old not in RANK or new not in RANK:
                        typ="health_observation" if new in RANK else "health_unknown"
                    elif RANK[new]<RANK[old]:
                        typ="health_drop"
                    else:typ="health_increase_or_reset"
                    add(now,typ,player=p,evidence="filtered_health_state",before=old,after=new,
                        critical=new=="low" and typ=="health_drop",damage_attribution_confirmed=False)
        events.sort(key=lambda e:(e["timestamp_s"], e["type"],e.get("player",""),e.get("button","")))
        for e in events:
            counter+=1;e.update(event_id=f"{cid}:e{counter:05d}",capture_id=cid,round_label=round_no,block=bi)
        blocks.append({"block":bi,"round_label":round_no,"start":start,"end":end,"events":events,"states":states,"fight_start":fight_start})
    return blocks,people,has_health

def health_at(states, now):
    return {p: next((s for t,s in reversed(series) if t<=now),UNKNOWN) for p,series in states.items()}

def compact(events):
    """Compress adjacent attacks by player; do not cross other event boundaries."""
    out=[]
    for e in events:
        t=e["timestamp_s"]; typ=e["type"]
        if typ=="attack_input":
            cands=[{"name":c["name"],"input":c["input"],"pattern":c["pattern"],"requirements":c.get("requirements",[])} for c in e["move_candidates"]]
            motion=[c for c in cands if c["pattern"] in ("motion_pattern","charge_pattern")]
            normal=[c for c in cands if c["pattern"] not in ("motion_pattern","charge_pattern")]
            # Select at most 6 candidates; retain ambiguity count and total in raw events.
            display=motion[:4]+normal[:max(0,6-len(motion[:4]))]
            item={"time_s":t,"button":e["button"],"absolute_direction":e["absolute_direction"],
                  "candidate_count":len(cands),"candidates":display}
            last=out[-1] if out else {}
            if last.get("type")=="attack_sequence" and last["player"]==e["player"] and t-last["end_s"]<=.5 and t-last["start_s"]<=1.5:
                last["end_s"]=t;last["inputs"].append(item);last["event_ids"].append(e["event_id"])
            else:
                out.append({"type":"attack_sequence","player":e["player"],"start_s":t,"end_s":t,"inputs":[item],"event_ids":[e["event_id"]],"execution_confirmed":False})
        else:
            out.append({k:v for k,v in e.items() if k not in ("capture_id","block","round_label")})
    return out

def relevance(events):
    # Maximum per kind prevents repeated presses becoming overwhelming evidence.
    weights={"health_drop":6,"round_end_marker":4,"rc_input":4}
    attack=[e for e in events if e["type"]=="attack_input"]
    score=sum(w for typ,w in weights.items() if any(e["type"]==typ for e in events))
    if any(e.get("critical") for e in events):score+=2
    if any(e["type"]=="attack_input" and any(c["pattern"] in ("charge_pattern","motion_pattern") for c in e["move_candidates"]) for e in events):score+=3
    if len(attack)>=2:score+=2
    elif attack:score+=1
    return score

def make_windows(blocks, people, cid, has_health, split, known, window=5.,stride=2.5,threshold=4):
    """Focus intervals partition time; context overlaps but cannot be narrated twice."""
    for b in blocks:
        events=b["events"]; times=[e["timestamp_s"] for e in events]; start=b["start"];end=b["end"]
        cursor=start; i=0
        while cursor<end-1e-7:
            stop=min(end,cursor+stride); begin=max(start,stop-window)
            # Last partial window also owns its complete focus interval.
            begin=min(begin,cursor)
            idx=bisect.bisect_left(times,cursor); last=bisect.bisect_left(times,stop)
            if stop==end:last=len(events)
            prior=events[bisect.bisect_left(times,begin):idx]; focus=events[idx:last]
            score=relevance(focus)
            selected=score>=threshold
            before=health_at(b["states"],cursor-1e-7);after=health_at(b["states"],stop-1e-7)
            # New positive health observations only establish state; not hits.
            yield {"window_id":f"{cid}:b{b['block']}:w{i:04d}","capture_id":cid,"split":split,
                "round_label":b["round_label"],"window_s":[stamp(begin),stamp(stop)],"focus_s":[stamp(cursor),stamp(stop)],
                "players":people,"knowledge_available":known,"has_health_columns":has_health,
                "health_before":before,"health_after":after,"score":score,"narrate":selected,
                "context_events":compact(prior),"new_events":compact(focus),
                "new_event_ids":[e["event_id"] for e in focus],
                "constraints":["Inputs are not confirmed moves or hits.","Health states are ordinal, not damage amounts.","Round labels and audio markers may be incomplete.","Do not infer a winner or causal damage attribution.","Only narrate new events; context is continuity only."]}
            cursor=stop;i+=1

def iter_captures(root):
    """Read ZIPs directly; also supports extracted paired files."""
    p=Path(root)
    zips=[p] if p.is_file() else sorted(p.rglob("*.zip"))
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for n in sorted(z.namelist()):
                if not n.endswith("_metadados.json"):continue
                meta=json.loads(z.read(n))
                csv_name=str(PurePosixPath(n).parent/meta["files"]["commands"])
                yield str(zp.name),n,meta,z.read(csv_name)
    if p.is_dir():
        for mp in sorted(p.rglob("*_metadados.json")):
            meta=json.loads(mp.read_text(encoding="utf-8-sig"))
            yield str(mp.parent.relative_to(p)),mp.name,meta,(mp.parent/meta["files"]["commands"]).read_bytes()

def choose_split(group, splitmap):
    if group in splitmap:return splitmap[group]
    n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    return "train" if n<80 else "validation" if n<90 else "test"

def run(args):
    if args.window<args.stride or args.stride<=0:raise ValueError("Require window >= stride > 0")
    kb=Knowledge(args.knowledge); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    splits=json.loads(Path(args.split_map).read_text()) if args.split_map else {}
    seen=set(); stats=collections.Counter(); types=collections.Counter(); matches=[]; by_split=collections.defaultdict(collections.Counter)
    by_character=collections.defaultdict(collections.Counter); motion_names=collections.defaultdict(collections.Counter)
    with (out/"events.jsonl").open("w",encoding="utf8") as ef,(out/"event_windows.jsonl").open("w",encoding="utf8") as wf,(out/"narration_windows.jsonl").open("w",encoding="utf8") as nf:
        for archive,member,meta,content in iter_captures(args.input):
            digest=hashlib.sha256(content).hexdigest()
            if digest in seen:stats["duplicate_csvs_skipped"]+=1;continue
            seen.add(digest); cid="cap_"+digest[:20]
            df=pd.read_csv(io.BytesIO(content),keep_default_na=False,low_memory=False)
            expected=["Timestamp","Round","Evento",*[b+j for j in ("J1","J2") for b in DIRS+BUTTONS]]
            missing=set(expected)-set(df.columns)
            if missing:raise ValueError(f"{member}: missing {missing}")
            if len(df)!=meta.get("rows",len(df)):raise ValueError(f"{member}: row count mismatch")
            if not np.isfinite(df.Timestamp).all() or not df.Timestamp.is_monotonic_increasing:raise ValueError(f"{member}: timestamps invalid")
            if not df[[b+j for j in ("J1","J2") for b in DIRS+BUTTONS]].isin([0,1,2,3]).all().all():raise ValueError(f"{member}: invalid input code")
            neg=int((df.Timestamp<0).sum());df=df[df.Timestamp>=0].reset_index(drop=True)
            if df.empty:continue
            group=meta.get("timestamp",{}).get("app_run_id") or (archive+":"+str(PurePosixPath(member).parent))
            split=choose_split(group,splits)
            blocks,people,has_health=build_events(df,meta,kb,cid,args.motion,args.charge,args.health_confirm)
            available={p:kb.contains(c) for p,c in people.items()}
            cnt=collections.Counter()
            for b in blocks:
                for e in b["events"]:
                    dump_line(ef,e);types[e["type"]]+=1;cnt["events"]+=1
                    if e["type"]=="attack_input":
                        char=people[e["player"]]; bc=by_character[char]; bc["attack_inputs"]+=1
                        if e["move_candidates"]:
                            cnt["attacks_with_candidates"]+=1;bc["attacks_with_candidates"]+=1
                        motion={c["name"] for c in e["move_candidates"] if c["pattern"] in ("motion_pattern","charge_pattern")}
                        if motion:
                            bc["attacks_with_motion_candidates"]+=1
                            motion_names[char].update(motion)
            for w in make_windows(blocks,people,cid,has_health,split,available,args.window,args.stride,args.threshold):
                cnt["windows"]+=1;dump_line(wf,w)
                if w["narrate"]:
                    cnt["narration_windows"]+=1;dump_line(nf,w)
                    if any(s!="unknown" for s in w["health_after"].values()):cnt["selected_with_known_end_health"]+=1
            matches.append({"capture_id":cid,"sha256":digest,"source_archive":archive,"source_metadata":member,
                 "source_session_id":meta["session_id"],"group":group,"split":split,"players":people,"knowledge_available":available,
                 "has_health_columns":has_health,"rows":len(df),"negative_rows_dropped":neg,"duration_s":meta.get("duration_s"),"round_blocks":len(blocks),**cnt})
            stats.update(cnt);stats["captures"]+=1;stats["negative_rows_dropped"]+=neg;stats["rows_processed"]+=len(df)
            by_split[split].update(cnt);by_split[split]["captures"]+=1
            if len(matches)%20==0:print(f"{len(matches)} captures processed",flush=True)
    (out/"captures.json").write_text(json.dumps(matches,ensure_ascii=False,indent=2),encoding="utf8")
    report={"totals":dict(stats),"event_types":dict(types),"by_split":dict(by_split),"knowledge_characters":len(kb.characters),
            "missing_knowledge":sorted({m["players"][p] for m in matches for p,a in m["knowledge_available"].items() if not a}),
            "unsupported_pattern_parts":dict(kb.skipped),"compiled_moves_by_character":{kb.characters[c]:len(v) for c,v in kb.compiled_moves.items()},"by_character":dict(by_character),"motion_candidate_mentions_by_character":dict(motion_names),"parameters":{"window_s":args.window,"stride_s":args.stride,"threshold":args.threshold,"motion_s":args.motion,"charge_s":args.charge,"health_confirm_s":args.health_confirm}}
    (out/"processing_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    (out/"unsupported_patterns.json").write_text(json.dumps(kb.skipped_details,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True,help="ZIP or directory with ZIPs or extracted CSV/JSON pairs")
    ap.add_argument("--knowledge",required=True,help="Dustloop ZIP, character directory, or glossary JSON")
    ap.add_argument("--out",default="processed")
    ap.add_argument("--split-map",help="JSON mapping app_run_id -> train/validation/test")
    ap.add_argument("--window",type=float,default=5.)
    ap.add_argument("--stride",type=float,default=2.5)
    ap.add_argument("--threshold",type=int,default=4)
    ap.add_argument("--motion",type=float,default=.75)
    ap.add_argument("--charge",type=float,default=.5)
    ap.add_argument("--health-confirm",type=float,default=.15)
    run(ap.parse_args())
if __name__=="__main__":main()
