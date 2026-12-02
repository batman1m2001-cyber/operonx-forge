"""Minimal QLoRA SFT: a LoRA adapter on a 4-bit base model, with Hugging Face Trainer.

This is an ordinary training script, not part of Forge. Forge only provides the contract:
  inputs   base (an HF model dir), data (a dir with train.jsonl: {"messages": [...]} per line)
  output   adapter (a peft-adapter dir)
  plus     params, a checkpoint dir that survives a crash (`forge resume`), and a metrics file.

Without a GPU it trains in full precision on CPU (for a quick local check with a tiny model).
"""
import json
import math
import os

import torch
from forge_runtime import checkpoint_dir, inp, log_metric, out, params
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling,
                          Trainer, TrainerCallback, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

p = params(epochs=3, lr=2e-4, batch=4, max_len=256, lora_r=16, save_steps=10, crash_at_step=-1)
gpu = torch.cuda.is_available()

tok = AutoTokenizer.from_pretrained(inp("base"))
rows = [json.loads(line) for line in open(os.path.join(inp("data"), "train.jsonl"), encoding="utf-8") if line.strip()]
train = [tok(tok.apply_chat_template(r["messages"], tokenize=False), truncation=True, max_length=p["max_len"]) for r in rows]
print(f"{len(train)} examples, gpu={gpu}", flush=True)

if gpu:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(inp("base"), quantization_config=quant, device_map={"": 0}, dtype=dtype)
    model = prepare_model_for_kbit_training(model)
else:
    dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(inp("base"), dtype=dtype)
model = get_peft_model(model, LoraConfig(r=p["lora_r"], lora_alpha=2 * p["lora_r"], lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()


class ForgeMetrics(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        nums = {k: round(v, 5) for k, v in (logs or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
        if nums:
            log_metric(step=state.global_step, **nums)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step == p["crash_at_step"]:
            raise SystemExit(f"crashing on purpose at step {state.global_step} (to try `forge resume`)")


ckpt = checkpoint_dir()
args = TrainingArguments(
    output_dir=ckpt, num_train_epochs=p["epochs"], per_device_train_batch_size=p["batch"], learning_rate=p["lr"],
    lr_scheduler_type="cosine", warmup_steps=2, logging_steps=1, save_steps=p["save_steps"], save_total_limit=1,
    bf16=gpu and dtype == torch.bfloat16, fp16=gpu and dtype == torch.float16, report_to=[], seed=0,
)
trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
                  callbacks=[ForgeMetrics()])
last = get_last_checkpoint(ckpt) if os.path.isdir(ckpt) else None
if last:
    print(f"resuming from {last}", flush=True)
result = trainer.train(resume_from_checkpoint=last)

adapter = out("adapter")
model.save_pretrained(adapter)
tok.save_pretrained(adapter)
with open(os.path.join(adapter, "forge.json"), "w") as f:
    json.dump({"train_loss": round(result.training_loss, 5), "examples": len(train), "resumed_from": last}, f)
print(f"adapter saved, train_loss {result.training_loss:.4f}", flush=True)
