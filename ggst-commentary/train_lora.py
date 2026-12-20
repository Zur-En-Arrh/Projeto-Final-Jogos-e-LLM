"""Assistant-only SFT, using ordinary BF16 LoRA (not 4-bit)."""
import argparse, random
from pathlib import Path
from common import DATA,MODEL,load_data,encode_example,pad_records,write_json,sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=str(DATA));p.add_argument("--model",default=MODEL)
    p.add_argument("--revision",default="main")
    p.add_argument("--out",default="runs/lora");p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--max-length",type=int,default=2048);p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--max-steps",type=int,default=-1);p.add_argument("--train-limit",type=int)
    p.add_argument("--val-limit",type=int);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",default=None)
    a=p.parse_args()
    import torch, transformers, peft, accelerate
    from transformers import AutoTokenizer,AutoModelForCausalLM,Trainer,TrainingArguments,set_seed
    from peft import LoraConfig,get_peft_model,TaskType
    if not torch.cuda.is_available():raise SystemExit("Run check_gpu.py first; a CUDA GPU is required.")
    if a.max_length<128 or a.grad_accum<1 or a.epochs<=0 or a.max_steps==0:raise ValueError("invalid training parameters")
    if a.train_limit is not None and a.train_limit<1 or a.val_limit is not None and a.val_limit<1:raise ValueError("limits must be positive")
    out=Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.resume:raise SystemExit("Output not empty; use another --out or --resume exact checkpoint.")
    set_seed(a.seed)
    train,val,test,system=load_data(a.data)
    rng=random.Random(a.seed)
    if a.train_limit:train=rng.sample(train,min(a.train_limit,len(train)))
    if a.val_limit:val=rng.sample(val,min(a.val_limit,len(val)))
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    features=[encode_example(tok,r["messages"],a.max_length) for r in train]
    val_features=[encode_example(tok,r["messages"],a.max_length) for r in val]
    print("Examples:",len(features),len(val_features),"max token length:",max(len(x["input_ids"]) for x in features+val_features))
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,torch_dtype=dtype,attn_implementation="sdpa")
    resolved=getattr(model.config,"_commit_hash",None) or a.revision
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=0.05,
                              target_modules=["q_proj","k_proj","v_proj","o_proj"],bias="none"))
    model.print_trainable_parameters()
    def collate(fs):
        return {k:torch.tensor(v,dtype=torch.long) for k,v in pad_records(fs,tok.pad_token_id).items()}
    args=TrainingArguments(output_dir=str(out),per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,num_train_epochs=a.epochs,max_steps=a.max_steps,
        learning_rate=1e-4,warmup_ratio=0.03,lr_scheduler_type="cosine",weight_decay=0.01,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,optim="adamw_torch",
        logging_steps=5,logging_first_step=True,eval_strategy="epoch",save_strategy="epoch",
        save_total_limit=2,load_best_model_at_end=True,metric_for_best_model="eval_loss",
        greater_is_better=False,prediction_loss_only=True,remove_unused_columns=False,
        dataloader_num_workers=0,report_to=[],seed=a.seed,data_seed=a.seed)
    trainer=Trainer(model=model,args=args,train_dataset=features,eval_dataset=val_features,
                    processing_class=tok,data_collator=collate)
    out.mkdir(parents=True,exist_ok=True)
    config={"base_model":a.model,"revision":resolved,"requested_revision":a.revision,"seed":a.seed,
            "dtype":str(dtype),"method":"LoRA","max_length":a.max_length,"train_examples":len(train),
            "validation_examples":len(val),"epochs":a.epochs,"max_steps":a.max_steps,"grad_accum":a.grad_accum,
            "versions":{"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"accelerate":accelerate.__version__},
            "hashes":{n:sha256(Path(a.data)/n) for n in ("train.jsonl","validation.jsonl","test_inputs.jsonl")},
            "system":system}
    if a.resume:
        import json
        old=json.loads((out/"experiment_config.json").read_text(encoding="utf8"))
        if old!=config:raise ValueError("Resume configuration changed; use exact previous settings.")
    write_json(out/"experiment_config.json",config)
    result=trainer.train(resume_from_checkpoint=a.resume)
    final=out/"adapter"
    trainer.save_model(str(final));tok.save_pretrained(str(final))
    write_json(final/"experiment_config.json",config)
    write_json(out/"training_metrics.json",{"train":result.metrics,"validation":trainer.evaluate(),"history":trainer.state.log_history})
    print("Saved adapter:",final)

if __name__=="__main__":main()
