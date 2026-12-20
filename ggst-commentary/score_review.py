"""Unblind completed human annotations and aggregate separate rubric dimensions."""
import argparse,csv,json,statistics
from pathlib import Path
from common import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--review",required=True);p.add_argument("--key",required=True);p.add_argument("--out",default="human_metrics.json");a=p.parse_args()
    keys=json.loads(Path(a.key).read_text(encoding="utf8"));key={r["window_id"]:r for r in keys}
    fields={"factual_error_0_or_1":{0,1},"salient_event_0_or_1":{0,1},"appropriate_silence_0_or_1":{0,1},"naturalness_1_to_5":{1,2,3,4,5}}
    data={"baseline":{f:[] for f in fields},"lora":{f:[] for f in fields}}
    seen=set()
    with open(a.review,encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            i=r["window_id"]
            if i not in key or i in seen:raise ValueError("review ID missing or duplicate")
            seen.add(i)
            for tag in "AB":
                method=key[i][tag]
                for name,choices in fields.items():
                    v=r[f"{tag}_{name}"].strip()
                    if v:
                        if int(v) not in choices:raise ValueError(f"bad score: {i} {tag} {name}")
                        data[method][name].append(int(v))
    result={"reviewed_windows_in_file":len(seen),"planned_windows":len(key),"metrics":{
        method:{field:{"n":len(vals),"mean":round(statistics.mean(vals),4) if vals else None}
                for field,vals in dimensions.items()} for method,dimensions in data.items()}}
    write_json(a.out,result);print(json.dumps(result,indent=2))
if __name__=="__main__":main()
