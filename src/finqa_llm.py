"""Qwen inference and LoRA training on the FinQA program target."""
from collections import Counter, defaultdict
from math import ceil, isfinite
import os
from pathlib import Path
import random

os.environ.setdefault("USE_TF", "0")

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from finqa_core import evidence_rows, execute, full_context, inference_input, parse_program, read_json, write_json

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DIRECT_SYSTEM = "Answer financial numerical questions. Return only the final answer with the correct unit. Do not explain."
PROGRAM_SYSTEM = (
    "Translate the financial question into one FinQA program using the evidence. Return only the program. "
    "Use add, subtract, multiply, divide, exp, greater, table_max, table_min, table_sum, table_average. "
    "Separate calls with comma and space. Use #0, #1, etc. to reference earlier results. "
    "Use a number, a percentage literal, or const_100 (const_m1 for minus one) as needed. "
    "Table operations take the exact row label and none. Include all steps required to answer the question. "
    "Example syntax: subtract(20, 10), divide(#0, 10)."
)


class Qwen:
    def __init__(self, model_name=MODEL_ID, device="auto", seed=42, *, compact=False):
        self.name = model_name
        self.seed = seed
        self.compact = compact
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Choose a GPU runtime or --device cpu.")
        self.device = torch.device(device)
        self.dtype = torch.float32
        if device == "cuda":
            native_bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
            self.dtype = torch.bfloat16 if native_bf16 else torch.float16
        self.model = None
        self.adapter = None
        self.options = {"revision": MODEL_REVISION} if model_name == MODEL_ID else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **self.options)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def base(self):
        set_seed(self.seed)
        return AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=self.dtype, **self.options).to(self.device)

    def release(self):
        self.model, self.adapter = None, None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load(self, adapter=None):
        if self.model is not None and self.adapter == adapter:
            return
        self.release()
        self.model = self.base()
        if adapter is not None:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.adapter = adapter
        self.model.eval()

    def prompt(self, system, user):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True,
        )

    def direct_prompt(self, sample):
        return self.prompt(DIRECT_SYSTEM, f"{full_context(sample)}\n\nQuestion: {sample['qa']['question']}")

    def program_prompt(self, sample, evidence, max_prompt):
        question = sample["qa"]["question"]
        candidates = evidence_rows(sample)
        visible = list(evidence)
        while True:
            shown = list(visible)
            if self.compact:
                shown = list(dict.fromkeys(["table_0", *visible]))
                lines = []
                for key in sorted(shown, key=lambda k: (k.split("_")[0], int(k.split("_")[-1]))):
                    kind, index = key.split("_")
                    content = " | ".join(sample["table"][int(index)]) if kind == "table" else candidates[key]
                    lines.append(f"[{key}] {content}")
                document = "\n".join(lines)
                user = f"Question: {question}\n\nEvidence (table_0 lists column names):\n{document}"
            else:
                document = "\n".join(f"[{key}] {candidates[key]}" for key in shown)
                user = f"Evidence:\n{document}\n\nQuestion: {question}"
            tokens = self.prompt(PROGRAM_SYSTEM, user)
            if len(tokens) <= max_prompt:
                return tokens, shown
            if not visible:
                raise ValueError(f"Question {sample['id']} exceeds the prompt limit")
            visible.pop()

    def generate(self, prompts, max_new_tokens, *, beams=1):
        if not prompts:
            return []
        self.load(self.adapter)
        pad_id = self.tokenizer.pad_token_id
        width = max(map(len, prompts))
        input_ids = torch.tensor([[pad_id] * (width - len(row)) + row for row in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in prompts], device=self.device)
        with torch.inference_mode():
            sequences = self.model.generate(input_ids=input_ids, attention_mask=mask, do_sample=False,
                                            max_new_tokens=max_new_tokens, pad_token_id=pad_id, use_cache=True,
                                            num_beams=beams, num_return_sequences=beams)
        sequences = sequences[:, width:].tolist()
        eos = self.model.generation_config.eos_token_id
        eoses = set(eos if isinstance(eos, list) else [eos])
        return [
            (self.tokenizer.decode(sequence, skip_special_tokens=True).strip(),
             len(sequence) == max_new_tokens and not eoses.intersection(sequence))
            for sequence in sequences
        ]


    def generate_programs(self, prompts, max_new_tokens, samples, evidence, *, beams=1):
        outputs = self.generate(prompts, max_new_tokens, beams=beams)
        if beams == 1:
            return outputs
        selected = []
        for index, (sample, ids) in enumerate(zip(samples, evidence, strict=True)):
            candidates = outputs[index * beams:(index + 1) * beams]
            visible = set(ids)
            table = [row for i, row in enumerate(sample["table"]) if f"table_{i}" in visible]
            chosen = candidates[0]
            for candidate in candidates:
                try:
                    execute(parse_program(candidate[0]), table)
                except (ValueError, ArithmeticError):
                    continue
                chosen = candidate
                break
            selected.append(chosen)
        return selected


def training_plan(records, step_aware, seed):
    counts = [len(parse_program(sample["qa"]["program"])) for sample in records]
    if not step_aware:
        return list(records)
    # Retain the same source pool and number of optimizer examples.
    weights = [1 if count == 1 else 2 if count == 2 else 4 for count in counts]
    return random.Random(seed).choices(records, weights=weights, k=len(records))


def collator(rows, pad_id):
    width = max(len(row["input_ids"]) for row in rows)
    inputs, masks, labels = [], [], []
    for row in rows:
        padding = width - len(row["input_ids"])
        inputs.append(row["input_ids"] + [pad_id] * padding)
        masks.append([1] * len(row["input_ids"]) + [0] * padding)
        labels.append(row["labels"] + [-100] * padding)
    result = {key: torch.tensor(value) for key, value in
              (("input_ids", inputs), ("attention_mask", masks), ("labels", labels))}
    if "loss_weight" in rows[0]:
        result["loss_weight"] = torch.tensor([row["loss_weight"] for row in rows])
    return result


class StepWeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weight = inputs.pop("loss_weight")
        if weight.numel() != 1:
            raise ValueError("Step-weighted training expects one example per device")
        outputs = model(**inputs)
        loss = outputs.loss * weight[0]
        return (loss, outputs) if return_outputs else loss


def epoch_losses(history):
    groups = defaultdict(list)
    for entry in history:
        if "loss" in entry:
            groups[ceil(entry["epoch"])].append(float(entry["loss"]))
    return [{"epoch": epoch, "optimizer_steps_logged": len(losses), "mean_logged_loss": sum(losses) / len(losses)}
            for epoch, losses in sorted(groups.items())]


def train_adapter(qwen, records, rankings, output, *, step_aware, epochs, k, max_prompt, new_tokens, seed,
                  accumulation=8, full_data=False):
    output = Path(output)
    loss_weighted = full_data and step_aware
    selected = list(records) if full_data else training_plan(records, step_aware, seed)
    step_weights = {"1": 1.0, "2": 1.5, "3+": 2.0} if loss_weighted else None
    configuration = {
        "model": qwen.name, "model_revision": qwen.options.get("revision"), "seed": seed,
        "epochs": epochs, "k": k, "max_prompt": max_prompt, "generation_tokens": new_tokens,
        "adapter_type": "step_aware" if step_aware else "control",
        "step_weights": step_weights if full_data else ({"1": 1, "2": 2, "3+": 4} if step_aware else None),
        "step_weight_mode": "loss" if loss_weighted else ("resample" if step_aware else None),
        "full_data": full_data, "compact_prompt": qwen.compact,
        "example_ids": [s["id"] for s in selected], "gradient_accumulation": accumulation,
        "precision": str(qwen.dtype),
    }
    plan_path = output / "training_plan.json"
    if plan_path.is_file() and read_json(plan_path) != configuration:
        raise ValueError(f"{output} already contains a different training plan. Use a new results directory.")
    write_json(plan_path, configuration)
    adapter = output / "adapter"
    diagnostics = output / "training_metrics.json"
    if (adapter / "adapter_config.json").is_file() and (adapter / "adapter_model.safetensors").is_file() and diagnostics.is_file():
        return adapter, read_json(diagnostics)

    qwen.release()
    unique_ids = set(configuration["example_ids"])
    prepared = {}
    for sample in records:
        if sample["id"] not in unique_ids:
            continue
        evidence = rankings[sample["id"]][:k]
        prompt, visible = qwen.program_prompt(inference_input(sample), evidence, max_prompt)
        target = qwen.tokenizer.encode(sample["qa"]["program"], add_special_tokens=False)
        target = target + [qwen.tokenizer.eos_token_id]
        prepared[sample["id"]] = {
            "input_ids": prompt + target, "labels": [-100] * len(prompt) + target,
            "target_tokens": len(target), "dropped_evidence": len(set(evidence) - set(visible)),
        }
        if loss_weighted:
            depth = len(parse_program(sample["qa"]["program"]))
            prepared[sample["id"]]["loss_weight"] = step_weights[str(depth) if depth < 3 else "3+"]
    examples = [prepared[key] for key in configuration["example_ids"]]
    if loss_weighted:
        mean_weight = sum(row["loss_weight"] for row in examples) / len(examples)
        for row in examples:
            row["loss_weight"] /= mean_weight
    diagnostics_base = {
        "samples_per_epoch": len(examples), "unique_samples": len(unique_ids),
        "source_step_counts": dict(Counter(str(len(parse_program(s["qa"]["program"]))) for s in records)),
        "training_step_counts": dict(Counter(str(len(parse_program(s["qa"]["program"]))) for s in selected)),
        "max_target_tokens": max(row["target_tokens"] for row in examples),
        "targets_over_generation_budget": sum(row["target_tokens"] > new_tokens for row in examples),
        "targets_truncated": 0,
        "prompts_with_dropped_evidence": sum(row["dropped_evidence"] > 0 for row in examples),
    }

    model = get_peft_model(qwen.base(), LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear" if full_data else ["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    use_cuda = qwen.device.type == "cuda"
    model.config.use_cache = False
    if use_cuda:
        model.enable_input_require_grads()
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"), num_train_epochs=epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05,
        fp16=use_cuda and qwen.dtype == torch.float16, bf16=use_cuda and qwen.dtype == torch.bfloat16,
        use_cpu=not use_cuda, gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, logging_strategy="steps", save_strategy="epoch", save_total_limit=2,
        remove_unused_columns=False, label_names=["labels"], report_to="none",
        seed=seed, data_seed=seed, optim="adamw_torch",
    )
    trainer_class = StepWeightedTrainer if loss_weighted else Trainer
    trainer = trainer_class(
        model=model, args=args, train_dataset=examples,
        data_collator=lambda batch: collator(batch, qwen.tokenizer.pad_token_id),
    )
    if loss_weighted:
        trainer.model_accepts_loss_kwargs = False
    checkpoint_root = output / "checkpoints"
    checkpoint = get_last_checkpoint(str(checkpoint_root)) if checkpoint_root.is_dir() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    model.save_pretrained(adapter)
    diagnostics_base["epoch_loss"] = epoch_losses(trainer.state.log_history)
    diagnostics_base["trainer_log"] = [
        {key: None if isinstance(value, float) and not isfinite(value) else value for key, value in entry.items()}
        for entry in trainer.state.log_history
    ]
    write_json(diagnostics, diagnostics_base)
    del trainer, model
    qwen.release()
    return adapter, diagnostics_base
