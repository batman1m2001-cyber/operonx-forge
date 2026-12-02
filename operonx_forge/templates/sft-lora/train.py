"""LoRA fine-tune of a chat model on a `chat` dataset, with Hugging Face Trainer.

Follows the Forge project standard, https://github.com/batman1m2001-cyber/operonx-forge/blob/main/docs/CONVENTION.md:
  inputs   base  an HF model folder (on a GPU it is loaded in 4-bit: QLoRA)
           data  a dataset folder in the chat format: train.jsonl, optional eval.jsonl
  output   adapter  a peft-adapter (adapter weights + tokenizer + forge.json card)
  params   every tunable value, declared below and set in forge.toml
The loss is computed on the final assistant message only: the prompt teaches nothing.
Without a GPU it trains in full precision on CPU (that is how `forge check` runs it, on a tiny model).
"""
import json
import os

import torch
from forge_runtime import hf_train, inp, log_metric, out, params, seed_everything, write_card, checkpoint_dir
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

p = params(seed=0, epochs=3, max_steps=-1, lr=2e-4, batch=4, grad_accum=1, max_len=1024, lora_r=16,
           save_steps=50, logging_steps=10)
seed_everything(p["seed"])
gpu = torch.cuda.is_available()

tok = AutoTokenizer.from_pretrained(inp("base"))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def load_split(name):
    path = os.path.join(inp("data"), name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def token_ids(msgs, **kw):
    enc = tok.apply_chat_template(msgs, tokenize=True, **kw)
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)  # transformers 5 returns a BatchEncoding


def encode(row):
    """Tokens of the whole conversation; labels only on the final assistant message."""
    msgs = row["messages"]
    full = token_ids(msgs, add_generation_prompt=False)[: p["max_len"]]
    prompt = token_ids(msgs[:-1], add_generation_prompt=True)
    n = len(prompt) if full[: len(prompt)] == prompt else 0  # a template that rewrites history: learn every token
    labels = [-100] * min(n, len(full)) + full[n:]
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}


train_rows, eval_rows = load_split("train.jsonl"), load_split("eval.jsonl")
train = [encode(r) for r in train_rows]
evals = [encode(r) for r in eval_rows] if eval_rows else None
print(f"{len(train)} train / {len(evals or [])} eval examples, gpu={gpu}", flush=True)

if gpu:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(inp("base"), quantization_config=quant, device_map={"": 0}, dtype=dtype)
    model = prepare_model_for_kbit_training(model)
else:
    dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(inp("base"), dtype=dtype)
model = get_peft_model(model, LoraConfig(r=p["lora_r"], lora_alpha=2 * p["lora_r"], lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=checkpoint_dir(), seed=p["seed"], num_train_epochs=p["epochs"], max_steps=p["max_steps"],
    per_device_train_batch_size=p["batch"], per_device_eval_batch_size=p["batch"],
    gradient_accumulation_steps=p["grad_accum"], learning_rate=p["lr"], lr_scheduler_type="cosine", warmup_steps=0.03,  # a float < 1: a ratio of all steps
    logging_steps=p["logging_steps"], save_steps=p["save_steps"], save_total_limit=2,
    eval_strategy="steps" if evals else "no", eval_steps=p["save_steps"],
    bf16=gpu and dtype == torch.bfloat16, fp16=gpu and dtype == torch.float16, report_to=[],
)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=evals,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
result = hf_train(trainer)  # metrics, checkpoint_saved and resume, the Forge way

final = {"train_loss": round(result.training_loss, 5)}
if evals:
    final.update({k: round(v, 5) for k, v in trainer.evaluate().items() if isinstance(v, float)})
log_metric(step=int(trainer.state.global_step), **final)

model.save_pretrained(out("adapter"))
tok.save_pretrained(out("adapter"))
write_card("adapter", description="LoRA chat fine-tune (replace with what this adapter does)",
           metrics=final, examples={"train": len(train), "eval": len(evals or [])})
print(f"adapter saved: {final}", flush=True)
