"""Generate matched zero-shot or LoRA outputs without test reference labels."""
import argparse,time,json
from pathlib import Path
from common import DATA,MODEL,load_data,write_jsonl,write_json,sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=str(DATA));p.add_argument("--model",default=MODEL);p.add_argument("--revision",default="main")
    p.add_argument("--adapter");p.add_argument("--out",required=True);p.add_argument("--limit",type=int)
    p.add_argument("--max-new-tokens",type=int,default=64);a=p.parse_args()
    if a.limit is not None and a.limit<1 or a.max_new_tokens<1:raise ValueError("positive limits")
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available():raise SystemExit("Run check_gpu.py first.")
    _,_,test,system=load_data(a.data)
    h=sha256(Path(a.data)/"test_inputs.jsonl")
    if a.adapter:
        config=json.loads((Path(a.adapter)/"experiment_config.json").read_text(encoding="utf8"))
        a.model=config["base_model"];a.revision=config["revision"]
        if config["hashes"]["test_inputs.jsonl"]!=h or config["system"]!=system:raise ValueError("test/prompt mismatch")
    out=Path(a.out)
    if out.exists():raise SystemExit("Output exists; choose another --out")
    out.parent.mkdir(parents=True,exist_ok=True)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,torch_dtype=dtype,attn_implementation="sdpa").to("cuda")
    resolved=getattr(model.config,"_commit_hash",None) or a.revision
    if a.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,a.adapter)
        # Merge for comparable inference timing and no runtime adapter overhead.
        model=model.merge_and_unload()
    model.eval();model.config.use_cache=True
    def generate(r):
        messages=[{"role":"system","content":system},{"role":"user","content":r["model_input"]}]
        inp=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to("cuda")
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():
            ids=model.generate(**inp,do_sample=False,max_new_tokens=a.max_new_tokens,pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        gen=ids[0,inp["input_ids"].shape[1]:]
        return tok.decode(gen,skip_special_tokens=True).strip(),elapsed,len(gen)
    subset=test[:a.limit] if a.limit else test
    generate(subset[0]) # warm-up excluded from measurement
    predictions=[]
    for i,r in enumerate(subset,1):
        text,elapsed,ntok=generate(r)
        predictions.append({k:r[k] for k in ("window_id","capture_id","category")} | {"commentary":text,"seconds":elapsed,"generated_tokens":ntok})
        print(f"{i}/{len(subset)} {text}",flush=True)
    write_jsonl(out,predictions)
    write_json(out.with_suffix(".meta.json"),{"model":a.model,"revision":resolved,"adapter":a.adapter,
        "test_sha256":h,"system":system,"decoding":"greedy","max_new_tokens":a.max_new_tokens,
        "dtype":str(dtype),"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"transformers":transformers.__version__,
        "count":len(predictions)})
if __name__=="__main__":main()
