"""A captured match -> original telemetry prompts -> local LoRA -> timed narration.
Offline; same preprocessing and prompt construction as the training pipeline.
"""
from __future__ import annotations
import argparse, collections, hashlib, io, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from process_telemetry import Knowledge, DIRS, BUTTONS, build_events, make_windows
from format_windows import render

ROOT=Path(__file__).resolve().parent
KB=ROOT/"knowledge"/"ggst_rag_complete.zip"
RISK=re.compile(r"\b(?:counter[- ]?hit|combo(?:s)?|whiff(?:s|ed|ing)?|punish(?:es|ed|ing)?|wall[- ]?break|corner(?:ed)?|hit[- ]?confirm(?:ed)?|block(?:s|ed|ing)?|lands?|landed|connect(?:s|ed)?|winner|wins?|won|KO|knock(?:ed|s)?\s*out|perfect|burst|airborne|tension|meter|frame advantage|frame trap|cross[- ]?up|meaty|oki|mix[- ]?up|throw(?:s|n)?|grab(?:s|bed)?)\b",re.I)

def json_file(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2),encoding="utf-8")
def line(f, obj):
    f.write(json.dumps(obj,ensure_ascii=False)+"\n");f.flush()
def digest(b):return hashlib.sha256(b).hexdigest()

def preprocess(metadata, commands, knowledge):
    mp=Path(metadata);mb=mp.read_bytes();meta=json.loads(mb.decode("utf-8-sig"))
    if meta.get("format")!="ggst-input-log/2":raise ValueError("Expected metadata format ggst-input-log/2")
    if not all(meta.get("players",{}).get(p,{}).get("character") for p in ("p1","p2")):raise ValueError("Missing player characters in metadata")
    if not commands:
        filename=meta.get("files",{}).get("commands")
        if not filename:raise ValueError("Pass --commands; metadata has no commands filename")
        commands=mp.parent/filename
    cp=Path(commands)
    content=cp.read_bytes()
    df=pd.read_csv(io.BytesIO(content),keep_default_na=False,low_memory=False)
    columns=[b+j for j in ("J1","J2") for b in DIRS+BUTTONS]
    missing=set(["Timestamp","Round","Evento",*columns])-set(df.columns)
    if missing:raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if len(df)!=meta.get("rows",len(df)):raise ValueError("CSV row count differs from metadata. Check file pair.")
    if df.empty:raise ValueError("Empty capture")
    if not np.isfinite(df.Timestamp).all() or not df.Timestamp.is_monotonic_increasing:raise ValueError("Invalid or non-monotonic timestamps")
    if not df[columns].isin([0,1,2,3]).all().all():raise ValueError("Invalid input codes")
    neg=int((df.Timestamp<0).sum());df=df[df.Timestamp>=0].reset_index(drop=True)
    if df.empty:raise ValueError("No samples at nonnegative time")
    kb=Knowledge(knowledge);sha=digest(content);cid="cap_"+sha[:20]
    blocks,people,health=build_events(df,meta,kb,cid,motion_s=.75,charge_s=.5,health_confirm=.15)
    known={p:kb.contains(c) for p,c in people.items()}
    # Exact processing constants from the training run.
    windows=list(make_windows(blocks,people,cid,health,"inference",known,window=5.,stride=2.5,threshold=4))
    if not windows:raise ValueError("No temporal windows could be formed")
    report={"capture_id":cid,"session_id":meta.get("session_id"),"source_metadata":mp.name,"source_commands":cp.name,
            "metadata_sha256":digest(mb),"commands_sha256":sha,"players":people,"knowledge_available":known,
            "has_health_columns":health,"negative_rows_dropped":neg,"rows_processed":len(df),
            "round_blocks":len(blocks),"start_s":windows[0]["focus_s"][0],"end_s":windows[-1]["focus_s"][1],
            "windows":len(windows),"selected_by_relevance":sum(w["narrate"] for w in windows),
            "events":sum(len(b["events"]) for b in blocks),"window_s":5.,"stride_s":2.5,"threshold":4,
            "motion_s":.75,"charge_s":.5,"health_confirm_s":.15}
    if Path(knowledge).is_file():report["knowledge_sha256"]=digest(Path(knowledge).read_bytes())
    return blocks,windows,report

def should_generate(w,gate):
    # The prior processor selected the windows with score >= 4.
    return gate=="model" or w["narrate"]

def make_record(w,prompt,gate,generator=None):
    data={k:w[k] for k in ("window_id","capture_id","round_label","focus_s","players","score","narrate","new_event_ids","health_before","health_after")}
    data["model_input"]=prompt
    if not should_generate(w,gate):
        return {**data,"status":"gated","commentary":"SILENCE","raw_commentary":None,"seconds":None,"generated_tokens":None,"flags":[]}
    raw,elapsed,tokens=generator(prompt)
    clean=" ".join(raw.split())
    flags=[]
    if not clean:flags.append("empty_response")
    if clean=="SILENCE":
        status="model_silence"
    elif not clean:
        status="empty"
    else:
        status="narrated"
        if RISK.search(clean):flags.append("risk_term")
        if len(clean.split())>24:flags.append("over_24_words")
        if "SILENCE" in clean.split():flags.append("mixed_silence_output")
    return {**data,"status":status,"commentary":clean,"raw_commentary":raw,"seconds":elapsed,"generated_tokens":tokens,"flags":flags}

def srt_time(ms):
    ms=max(0,int(ms));s,milli=divmod(ms,1000);m,sec=divmod(s,60);h,m=divmod(m,60)
    return f"{h:02d}:{m:02d}:{sec:02d},{milli:03d}"

def plain_time(seconds):return srt_time(round(seconds*1000)).replace(",",".")
def export_timed(records,out,offset=0.0):
    srt=[];txt=[];skipped=0
    for r in records:
        if r["status"]!="narrated":continue
        a,b=r["focus_s"];comment=r["commentary"]
        txt.append(f"[{plain_time(a)} – {plain_time(b)}] R{r['round_label']} | {comment}")
        start=max(0,round((a+offset)*1000));end=round((b+offset)*1000)
        if end<=start:skipped+=1;continue
        # Exactly the observation interval, no fabricated sub-window event alignment.
        srt.append(f"{len(srt)+1}\n{srt_time(start)} --> {srt_time(end)}\n{comment}")
    (out/"narration.txt").write_text("\n".join(txt)+("\n" if txt else ""),encoding="utf-8")
    (out/"narration.srt").write_text("\n\n".join(srt)+("\n" if srt else ""),encoding="utf-8")
    return {"subtitle_cues":len(srt),"subtitle_intervals_skipped":skipped}

def load_generator(adapter,max_new_tokens,device):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    folder=Path(adapter)
    config=json.loads((folder/"experiment_config.json").read_text(encoding="utf-8"))
    for k in ("base_model","revision","system"):
        if not config.get(k):raise ValueError("Adapter experiment_config.json missing "+k)
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable. Run check_gpu.py in the training project first or use --device cpu (slow).")
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=="cuda" else torch.float32
    # Use the exact base revision and training system prompt stored with user adapter.
    tok=AutoTokenizer.from_pretrained(config["base_model"],revision=config["revision"])
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(config["base_model"],revision=config["revision"],torch_dtype=dtype,attn_implementation="sdpa").to(device)
    resolved=getattr(base.config,"_commit_hash",None)
    if resolved and re.fullmatch(r"[0-9a-f]{40}",config["revision"]) and resolved!=config["revision"]:raise ValueError("Base model revision mismatch")
    model=PeftModel.from_pretrained(base,folder).merge_and_unload()
    model.eval();model.config.use_cache=True
    def sync():
        if device=="cuda":torch.cuda.synchronize()
    def generate(prompt):
        msgs=[{"role":"system","content":config["system"]},{"role":"user","content":prompt}]
        inp=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(device)
        n=inp["input_ids"].shape[-1]
        if n+max_new_tokens>getattr(model.config,"max_position_embeddings",32768):raise ValueError("Input exceeds model context, no silent truncation")
        sync();start=time.perf_counter()
        with torch.inference_mode():
            ids=model.generate(**inp,do_sample=False,max_new_tokens=max_new_tokens,pad_token_id=tok.pad_token_id)
        sync();sec=time.perf_counter()-start
        generated=ids[0,n:]
        return tok.decode(generated,skip_special_tokens=True).strip(),sec,len(generated)
    return generate,{"base_model":config["base_model"],"revision":resolved or config["revision"],"adapter":str(folder.resolve()),
                     "system":config["system"],"device":device,"dtype":str(dtype),"max_new_tokens":max_new_tokens,"decoding":"greedy"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata",required=True);p.add_argument("--commands",help="If omitted, resolve metadata files.commands beside the JSON")
    p.add_argument("--knowledge",default=str(KB));p.add_argument("--adapter",help="The trained runs/lora/adapter directory, not the smoke checkpoint")
    p.add_argument("--out",required=True);p.add_argument("--gate",choices=["relevant","model"],default="relevant")
    p.add_argument("--dry-run",action="store_true",help="Only preprocess, no model/GPU needed")
    p.add_argument("--limit",type=int,help="Preview only the first N chronological windows");p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--max-new-tokens",type=int,default=64)
    p.add_argument("--subtitle-offset",type=float,default=0.,help="Adjust SRT timing only, in seconds")
    a=p.parse_args()
    if not a.dry_run and not a.adapter:p.error("--adapter required for inference")
    if a.limit is not None and a.limit<1 or a.max_new_tokens<1:p.error("positive limits required")
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):p.error("output directory not empty; choose new --out")
    start=time.perf_counter();blocks,windows,report=preprocess(a.metadata,a.commands,a.knowledge)
    report["preprocess_seconds"]=time.perf_counter()-start
    subset=windows[:a.limit] if a.limit else windows
    report.update({"gate":a.gate,"dry_run":a.dry_run,"windows_in_run":len(subset),
                   "partial_by_limit":len(subset)!=len(windows),"subtitle_offset_s":a.subtitle_offset,
                   "windows_to_infer":sum(should_generate(w,a.gate) for w in subset)})
    out.mkdir(parents=True,exist_ok=True)
    # Full event/temporal evidence (even if --limit limits only the narration preview).
    with (out/"events.jsonl").open("w",encoding="utf-8") as f:
        for b in blocks:
            for e in b["events"]:line(f,e)
    with (out/"windows.jsonl").open("w",encoding="utf-8") as f:
        for w in windows:line(f,{**w,"model_input":render(w)})
    json_file(out/"report.json",{**report,"status":"preprocessed"})
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if not all(report["knowledge_available"].values()):print("WARNING: some character knowledge missing; candidate names unavailable.",flush=True)
    if a.dry_run:return
    generate,model_info=load_generator(a.adapter,a.max_new_tokens,a.device)
    records=[]
    # Save incrementally; on interruption partial JSONL remains available.
    with (out/"narration.jsonl").open("w",encoding="utf-8") as f:
        for i,w in enumerate(subset,1):
            r=make_record(w,render(w),a.gate,generate)
            records.append(r);line(f,r)
            print(f"{i}/{len(subset)} {plain_time(w['focus_s'][0])} {r['status']}: {r['commentary']}",flush=True)
    timed=export_timed(records,out,a.subtitle_offset)
    report.update({"status":"completed","model":model_info,"statuses":dict(collections.Counter(r["status"] for r in records)),
                   "flagged_windows":sum(bool(r["flags"]) for r in records),
                   "model_inference_seconds":sum(r["seconds"] or 0 for r in records),
                   "total_wall_seconds":time.perf_counter()-start,**timed})
    json_file(out/"report.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
