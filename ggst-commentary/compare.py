"""Compare matched outputs; create a blind review sample, not a factual accuracy score."""
import argparse,collections,csv,json,random,re,statistics
from pathlib import Path
from common import DATA,load_data,read_jsonl,write_json,sha256

RISK=re.compile(r"\b(?:counter[- ]?hit|combo(?:s)?|whiff(?:s|ed|ing)?|punish(?:es|ed|ing)?|wall[- ]?break|corner(?:ed)?|hit[- ]?confirm(?:ed)?|block(?:s|ed|ing)?|lands?|landed|connect(?:s|ed)?|winner|wins?|won|KO|knock(?:ed|s)?\s*out|perfect|burst|airborne|tension|meter|frame advantage|frame trap|cross[- ]?up|meaty|oki|mix[- ]?up|throw(?:s|n)?|grab(?:s|bed)?)\b",re.I)

def metrics(preds,test):
    n=len(preds);tp=fp=fn=tn=0;spoken=[]
    flagged=0;empty=0;long=0
    for p,t in zip(preds,test):
        s=p["commentary"].strip();silent=s=="SILENCE";target=t["category"]=="silence"
        if silent and target:tp+=1
        elif silent:fp+=1
        elif target:fn+=1
        else:tn+=1
        if not silent:
            spoken.append(s)
            flagged+=bool(RISK.search(s))
            empty+=not bool(s)
            long+=len(s.split())>24
    pct=lambda x,y:round(x/y*100,2) if y else None
    times=[p["seconds"] for p in preds]
    return {"n":n,"silence_prediction_rate_pct":pct(tp+fp,n),
            "silence_precision_pct_vs_category_proxy":pct(tp,tp+fp),
            "silence_recall_pct_vs_category_proxy":pct(tp,tp+fn),
            "silence_confusion":{"tp":tp,"fp":fp,"fn":fn,"tn":tn},
            "risk_term_count_non_silent":flagged,"risk_term_rate_pct_non_silent":pct(flagged,len(spoken)),
            "empty_non_silent":empty,"over_24_words_non_silent":long,
            "average_words_non_silent":round(statistics.mean(len(s.split()) for s in spoken),2) if spoken else None,
            "unique_non_silent_rate_pct":pct(len(set(spoken)),len(spoken)),
            "mean_latency_ms":round(statistics.mean(times)*1000,2),
            "median_latency_ms":round(statistics.median(times)*1000,2),
            "p95_latency_ms":round(sorted(times)[max(0,__import__("math").ceil(.95*n)-1)]*1000,2)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=str(DATA));p.add_argument("--baseline",required=True);p.add_argument("--lora",required=True)
    p.add_argument("--out",default="results/comparison");p.add_argument("--review-size",type=int,default=40);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    _,_,test,system=load_data(a.data);by={r["window_id"]:r for r in test}
    sources=[read_jsonl(x) for x in (a.baseline,a.lora)]
    metas=[json.loads(Path(x).with_suffix(".meta.json").read_text(encoding="utf8")) for x in (a.baseline,a.lora)]
    for k in ("model","revision","test_sha256","system","decoding","max_new_tokens","dtype","gpu"):
        if metas[0][k]!=metas[1][k]:raise ValueError("Incomparable runs: "+k)
    if metas[0]["test_sha256"]!=sha256(Path(a.data)/"test_inputs.jsonl"):raise ValueError("test checksum mismatch")
    if metas[0]["adapter"] or not metas[1]["adapter"]:raise ValueError("baseline must have no adapter; lora must have one")
    ids=[[r["window_id"] for r in records] for records in sources]
    if not ids[0] or ids[0]!=ids[1] or len(set(ids[0]))!=len(ids[0]) or any(i not in by for i in ids[0]):raise ValueError("test windows mismatch")
    aligned=[by[i] for i in ids[0]]
    for rs in sources:
        if any(r["category"]!=t["category"] or r["capture_id"]!=t["capture_id"] for r,t in zip(rs,aligned)):raise ValueError("test metadata mismatch")
    result={k:metrics(v,aligned) for k,v in zip(("baseline","lora"),sources)}
    result["note"]="Metrics are proxies, not semantic factual-accuracy or human-style scores. Silence target is a telemetry category, not a human label."
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/"metrics.json",result)
    # Capture-balanced, category-stratified, blind within each window.
    if a.review_size<1:raise ValueError("review-size must be positive")
    rng=random.Random(a.seed);cats=collections.defaultdict(list)
    for i,r in enumerate(aligned):cats[r["category"]].append(i)
    for v in cats.values():rng.shuffle(v)
    chosen=[];seen=collections.Counter()
    while len(chosen)<min(len(aligned),a.review_size):
        for cat,v in sorted(cats.items()):
            if len(chosen)>=min(len(aligned),a.review_size):break
            if v:
                j=min(range(len(v)),key=lambda j:seen[aligned[v[j]]["capture_id"]])
                i=v.pop(j);chosen.append(i);seen[aligned[i]["capture_id"]]+=1
    rng.shuffle(chosen);key=[];review=[]
    for i in chosen:
        t=aligned[i];order=[0,1];rng.shuffle(order)
        entry={"window_id":t["window_id"],"category":t["category"],"observation":t["model_input"],
               "allowed_facts":json.dumps(t["facts"],ensure_ascii=False),
               "commentary_A":sources[order[0]][i]["commentary"],"commentary_B":sources[order[1]][i]["commentary"]}
        for tag in "AB":
            for field in ("factual_error_0_or_1","salient_event_0_or_1","appropriate_silence_0_or_1","naturalness_1_to_5","notes"):
                entry[f"{tag}_{field}"]=""
        review.append(entry);key.append({"window_id":t["window_id"],"A":"baseline" if order[0]==0 else "lora","B":"baseline" if order[1]==0 else "lora"})
    # Guard against spreadsheet formula interpretation of generated text.
    def safe(v):return "'"+v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v
    with (out/"blind_review.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(review[0]));writer.writeheader();writer.writerows([{k:safe(v) for k,v in r.items()} for r in review])
    write_json(out/"review_key.json",key)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":main()
