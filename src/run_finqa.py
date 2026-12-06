"""Command line entry point for the FinQA experiments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.request import urlopen

from finqa_core import (
    ARITHMETIC, OPS, REFERENCE, REVISION, eda, ensure_data, evidence_rows, execute, full_context, inference_input,
    load_data, load_official_evaluator,
    manifests, matches, normalize_answer, number, official_audit, parse_program, read_json,
    select_records, stats, write_json,
)

MIRROR_URL = ("https://huggingface.co/datasets/bevaya/FinQA/resolve/3d6a736bc67e06bc15fbf3618d88204a57c5b25e/"
              "data/validation-00000-of-00001.parquet")


def audit_mirror(data_dir, metrics, rows):
    import pyarrow.parquet as parquet

    file = data_dir / "mirror_validation.parquet"
    if not file.is_file():
        temporary = file.with_suffix(".part")
        with urlopen(MIRROR_URL, timeout=90) as response, temporary.open("wb") as output:
            copyfileobj(response, output)
        temporary.replace(file)
    mirror = {r["id"]: r["exe_ans"] for r in parquet.read_table(file, columns=["id", "exe_ans"]).to_pylist()}
    if set(mirror) != {r["id"] for r in rows}:
        raise ValueError("The two validation releases have different sample IDs")
    for row in rows:
        value = normalize_answer(mirror[row["id"]])
        row["mirror_exe_ans"] = mirror[row["id"]]
        row["mirror_exact"] = row["official_executed"] and row["official_result"] == value
        row["mirror_tolerance"] = row["official_executed"] and matches(row["official_result"], value)
    metrics.update({k: stats(sum(row[k] for row in rows), len(rows)) for k in ("mirror_exact", "mirror_tolerance")})


def save_metrics(root, label, result):
    write_json(root / f"{label}.json", result)
    print(f"{label}: {json.dumps(result, ensure_ascii=False)}", flush=True)


def canada_example(sample):
    table = sample["table"]
    numerator = number(table[3][4])
    denominator = number(table[5][4])
    return {
        "id": sample["id"], "cells": ["T[3,4]", "T[5,4]"], "values": [numerator, denominator],
        "python_percent": numerator / denominator * 100, "display_percent": f"{numerator / denominator:.2%}",
        "answer": sample["qa"]["answer"], "gold_program": sample["qa"]["program"],
    }


def cpu(args, splits, cohorts):
    root = args.output
    save_metrics(root, "eda", eda(splits))
    audit, rows = official_audit(splits["validation"], args.data / "official_evaluate.py")
    if not args.skip_mirror:
        audit_mirror(args.data, audit, rows)
    save_metrics(root, "evaluator_audit", audit)
    write_json(root / "evaluator_rows.json", rows)
    canada = select_records(splits, ["DVN/2007/page_58.pdf-2"])[0]
    save_metrics(root, "canada_example", canada_example(canada))
    decrease = select_records(splits, ["DRE/2012/page_40.pdf-1"])[0]
    gold_program = decrease["qa"]["program"]
    reported_program = "subtract(50079, 26643)"
    save_metrics(root, "missing_step_example", {
        "id": decrease["id"], "question": decrease["qa"]["question"], "gold_program": gold_program,
        "gold_result": execute(parse_program(gold_program), decrease["table"]),
        "reported_program": reported_program, "reported_program_result": execute(parse_program(reported_program), decrease["table"]),
    })
    rankings(args, splits, cohorts)


def rankings(args, splits, cohorts):
    from threadpoolctl import threadpool_limits
    from finqa_metrics import Retriever, retrieval_summary

    cache = args.output / "rankings.json"
    if cache.is_file():
        saved = read_json(cache)
        if saved["seed"] == args.seed and saved["data_revision"] == REVISION and saved["version"] == 2:
            return saved["rankings"]

    print("Training the evidence retriever with gold_inds on train...", flush=True)
    with threadpool_limits(limits=args.cpu_threads):
        ranker = Retriever(splits["train"], args.seed)
        selected_ids = dict.fromkeys(key for ids in cohorts.values() for key in ids)
        records = select_records(splits, selected_ids)
        ranked = {method: {sample["id"]: ranker.rank(inference_input(sample), method) for sample in records}
                  for method in ("tfidf", "supervised")}
    output = {}
    for split in ("tune_validation", "pilot_test", "retrieval_test", "final_test"):
        selected = select_records(splits, cohorts[split])
        output[split] = {
            method: {k: retrieval_summary(selected, [items[s["id"]] for s in selected], k) for k in (5, 10, 15)}
            for method, items in ranked.items()
        }
    save_metrics(args.output, "retriever", output)
    write_json(cache, {"seed": args.seed, "data_revision": REVISION, "version": 2, "rankings": ranked})
    return ranked


def run_rows(root, label, records, batch_size, evaluator):
    path = root / f"{label}_predictions.json"
    rows = read_json(path) if path.is_file() else []
    if len(rows) > len(records) or [r["id"] for r in rows] != [s["id"] for s in records[:len(rows)]]:
        raise ValueError(f"{path} has incompatible sample IDs. Use a new results directory.")
    checkpoint = len(rows)
    for index in range(len(rows), len(records), batch_size):
        rows.extend(evaluator(records[index:index + batch_size]))
        if len(rows) - checkpoint >= 20 or len(rows) == len(records):
            write_json(path, rows)
            print(f"{label}: {len(rows)}/{len(records)}", flush=True)
            checkpoint = len(rows)
    return rows


def run_baseline(args, qwen, records):
    from finqa_metrics import direct_row

    qwen.load()

    def evaluate(batch):
        prompts = [qwen.direct_prompt(inference_input(sample)) for sample in batch]
        accepted = [prompt for prompt in prompts if len(prompt) <= 3000]
        predictions = iter(qwen.generate(accepted, 80))
        return [
            {**direct_row(sample, next(predictions)[0] if len(prompt) <= 3000 else ""),
             "prompt_tokens": len(prompt), "over_context_limit": len(prompt) > 3000}
            for sample, prompt in zip(batch, prompts, strict=True)
        ]

    rows = run_rows(args.output, "baseline_30", records, args.batch_size, evaluate)
    save_metrics(args.output, "baseline_30", {field: stats(sum(row[field] for row in rows), len(rows))
                 for field in ("written_correct", "execution_reference_correct", "unparsed")})


NUMBER_IN_EVIDENCE = re.compile(r"[+\-\u2212]?\d[\d,]*(?:\.\d+)?\s*%?")


def choose_op(qwen, samples, with_context):
    system = ("Identify the first operation of a FinQA program. Return exactly one label: "
              + ", ".join(OPS) + ".")
    prompts = []
    for sample in samples:
        question = sample["qa"]["question"]
        if with_context:
            question = f"{full_context(sample)}\n\nQuestion: {question}"
        prompts.append(qwen.prompt(system, question))
    return [value.strip().lower() for value, _ in qwen.generate(prompts, 20)]


def generate_grounded_program(qwen, sample, operation, ids):
    candidates = evidence_rows(sample)
    evidence = "\n".join(f"[{key}] {candidates[key]}" for key in ids)
    question = sample["qa"]["question"]
    instruction = (f"Return only a complete FinQA program starting with {operation}. "
                   "Separate calls with comma and space. Use #0, #1, etc. for previous results. "
                   "Use numbers in the evidence or fixed FinQA constants (const_100, const_m1). "
                   "Use the exact row label and 'none' for a table operation.")
    prompt = qwen.prompt(instruction, f"{evidence}\nQuestion: {question}")
    return qwen.generate([prompt], 80)[0]


def grounding_error(sample, raw, operation, ids):
    try:
        steps = parse_program(raw)
        if steps[0][0] != operation:
            return "Output did not start with the selected operation"
        source = " ".join(evidence_rows(sample)[key] for key in ids)
        available = {number(item) for item in NUMBER_IN_EVIDENCE.findall(source)}
        table_labels = {row[0] for i, row in enumerate(sample["table"]) if f"table_{i}" in ids}
        for op, left, right in steps:
            if op not in ARITHMETIC:
                if left not in table_labels:
                    return "The table row does not occur in the selected evidence"
                continue
            for arg in (left, right):
                if arg.startswith("const_") or REFERENCE.fullmatch(arg):
                    continue
                if number(arg) not in available:
                    return "An operand does not occur in the selected evidence"
    except ValueError as exc:
        return str(exc)
    return None


def diagnostics(args, qwen, pilot_records, ranked, canada):
    from finqa_metrics import program_row, program_summary

    qwen.load()
    official = load_official_evaluator(args.data / "official_evaluate.py")

    def evaluate(batch):
        public_batch = [inference_input(sample) for sample in batch]
        question_ops = choose_op(qwen, public_batch, False)
        context_ops = choose_op(qwen, public_batch, True)
        rows = []
        for sample, public, question_op, context_op in zip(batch, public_batch, question_ops, context_ops, strict=True):
            ids = ranked["tfidf"][public["id"]][:10]
            if question_op in OPS:
                raw, hit = generate_grounded_program(qwen, public, question_op, ids)
                error = grounding_error(public, raw, question_op, ids)
            else:
                raw, hit, error = "", False, "Operation label could not be parsed"
            row = program_row(sample, raw, ids, hit, ungrounded_error=error, official=official)
            row["question_operation"] = question_op
            row["context_operation"] = context_op
            row["gold_first_operation"] = parse_program(sample["qa"]["program"])[0][0]
            rows.append(row)
        return rows

    rows = run_rows(args.output, "zero_shot_program_30", pilot_records, args.batch_size, evaluate)
    summary = program_summary(rows)
    summary["first_operation_accuracy"] = {
        field: stats(sum(r[field] == r["gold_first_operation"] for r in rows), len(rows))
        for field in ("question_operation", "context_operation")
    }
    save_metrics(args.output, "zero_shot_program_30", summary)

    sample = inference_input(canada)
    save_metrics(args.output, "canada_qwen", {**canada_model_example(qwen, sample), "answer": canada["qa"]["answer"]})


def canada_model_example(qwen, sample):
    table = sample["table"]
    cells = {f"T[{r},{c}]": (table[0][c], row[c]) for r, row in enumerate(table[1:], 1)
             for c in range(1, min(len(table[0]), len(row)))}
    context = "\n".join(f"{key} | {table[int(key[2:].split(',')[0])][0]} | {column} | {value}"
                        for key, (column, value) in cells.items())
    system = ("You select evidence from financial tables. The question asks for a percentage of a total. "
              "Select exactly two table cell IDs. NUMERATOR is the requested part. DENOMINATOR is the overall total. "
              "Both cells must measure the same quantity and have the same unit. Use only IDs that exist in the table. "
              "Do not calculate or explain. Output exactly two lines:\nNUMERATOR: T[row,col]\nDENOMINATOR: T[row,col]")
    prompt = qwen.prompt(system, f"Table:\n{context}\n\nQuestion: {sample['qa']['question']}")
    prediction, _ = qwen.generate([prompt], 60)[0]
    refs = re.fullmatch(r"\s*NUMERATOR:\s*(T\[\d+,\d+\])\s+DENOMINATOR:\s*(T\[\d+,\d+\])\s*", prediction)
    result = {"id": sample["id"], "prediction": prediction}
    if refs and refs[1] in cells and refs[2] in cells and cells[refs[1]][0] == cells[refs[2]][0]:
        try:
            numerator, denominator = (number(cells[ref][1]) for ref in refs.groups())
            result.update({"values": [numerator, denominator], "display_percent": f"{numerator / denominator:.2%}"})
        except (ValueError, ZeroDivisionError):
            pass
    return result


def evaluate_programs(args, qwen, records, ranked, k, label):
    from finqa_metrics import program_row, program_summary

    official = load_official_evaluator(args.data / "official_evaluate.py")

    def evaluate(batch):
        prompts = [qwen.program_prompt(inference_input(s), ranked[s["id"]][:k], args.max_prompt) for s in batch]
        generated = qwen.generate([tokens for tokens, _ in prompts], args.new_tokens)
        return [program_row(s, text, evidence, hit, len(tokens), official=official)
                for s, (tokens, evidence), (text, hit) in zip(batch, prompts, generated, strict=True)]

    rows = run_rows(args.output, label, records, args.batch_size, evaluate)
    summary = program_summary(rows)
    save_metrics(args.output, label, summary)
    return rows, summary


def lora_study(args, qwen, splits, cohorts, ranked):
    from finqa_llm import train_adapter
    from finqa_metrics import paired_accuracy

    def select(name):
        data = select_records(splits, cohorts[name])
        return data[:args.limit] if args.limit else data

    train = select_records(splits, cohorts["train_1600"][:args.train_size])
    common = {"epochs": args.epochs, "k": 15, "max_prompt": args.max_prompt, "new_tokens": args.new_tokens,
              "seed": args.seed, "accumulation": args.gradient_accumulation}
    supervised = ranked["supervised"]
    control, training_control = train_adapter(qwen, train, supervised, args.output / "control",
                                              step_aware=False, **common)
    qwen.load(control)
    if args.phase in ("lora", "all"):
        evaluate_programs(args, qwen, select("pilot_test"), supervised, 10, "lora_test_120")
    validation = select("tune_validation")
    tuning = {k: evaluate_programs(args, qwen, validation, supervised, k, f"validation_160_k{k}")[1]
              for k in (5, 10, 15)}
    best = max(tuning, key=lambda k: (tuning[k]["correct"]["correct"], -k))
    save_metrics(args.output, "selected_k", {"selected_k": best, "source": "control validation accuracy"})
    if args.phase in ("lora", "all"):
        for method, k in (("tfidf", 10), ("supervised", 10), ("supervised", 15)):
            evaluate_programs(args, qwen, select("retrieval_test"), ranked[method], k, f"test_200_{method}_k{k}")
    if args.phase in ("final", "all"):
        final = select("final_test")
        before, before_metrics = evaluate_programs(args, qwen, final, supervised, best, "final_control")
        treatment, training_treatment = train_adapter(qwen, train, supervised, args.output / "step_aware",
                                                       step_aware=True, **common)
        qwen.load(treatment)
        after, after_metrics = evaluate_programs(args, qwen, final, supervised, best, "final_step_aware")
        comparison = {
            "k": best, "training_step_counts_control": training_control["training_step_counts"],
            "training_step_counts_step_aware": training_treatment["training_step_counts"],
            "paired_accuracy": paired_accuracy(before, after, args.seed),
        }
        save_metrics(args.output, "final_comparison", comparison)
        write_final_report(args.output, comparison, before_metrics, after_metrics,
                           training_control, training_treatment, args.limit is not None or args.train_size != 1600
                           or args.epochs != 2)


def inspect_plan(args, qwen, splits, cohorts):
    from finqa_llm import training_plan

    source = select_records(splits, cohorts["train_1600"][:args.train_size])
    metadata = {}
    for sample in source:
        target = sample["qa"]["program"]
        metadata[sample["id"]] = (
            len(parse_program(target)), len(qwen.tokenizer.encode(target, add_special_tokens=False)) + 1,
        )
    result = {"examples_per_epoch": len(source), "requested_generation_budget": args.new_tokens,
              "tokenizer": qwen.name, "seed": args.seed}
    for label, aware in (("control", False), ("step_aware", True)):
        plan = training_plan(source, aware, args.seed)
        annotations = [metadata[sample["id"]] for sample in plan]
        result[label] = {
            "unique_examples": len({sample["id"] for sample in plan}),
            "step_distribution": dict(sorted(Counter(steps for steps, _ in annotations).items())),
            "max_target_tokens_including_eos": max(tokens for _, tokens in annotations),
            "targets_exceeding_80_tokens": sum(tokens > 80 for _, tokens in annotations),
            "targets_exceeding_requested_budget": sum(tokens > args.new_tokens for _, tokens in annotations),
        }
    save_metrics(args.output, "training_distribution", result)


def write_final_report(root, comparison, control, step_aware, train_control, train_aware, reduced):
    def display(result):
        rate = result["rate"]
        return f"{result['correct']}/{result['total']} ({rate:.2%})" if rate is not None else "—"

    lines = [
        "# Hoàn thiện thực nghiệm FinQA — Step-Aware Fine-tuning",
        "",
        "Kết quả kiểm tra kỹ thuật trên tập rút gọn." if reduced else
        "Hai adapter được so sánh trên cùng tập test giữ lại. K được chọn bằng accuracy của LoRA đối chứng trên validation.",
        "",
        f"Retriever có giám sát dùng K={comparison['k']}. Điểm thực thi dùng phép so sánh chính xác của evaluator FinQA gốc.",
        "",
        "| Số bước chuẩn | LoRA đối chứng | Step-Aware LoRA | Chênh lệch và khoảng tin cậy bootstrap 95% (điểm %) |",
        "| --- | --- | --- | --- |",
    ]
    labels = {"all": "Tất cả", "1": "1", "2": "2", "3+": "Từ 3", "2+": "Từ 2"}
    for group, result in comparison["paired_accuracy"].items():
        a = control["correct"] if group == "all" else control["by_steps"][group]["accuracy"]
        b = step_aware["correct"] if group == "all" else step_aware["by_steps"][group]["accuracy"]
        lower, upper = result["bootstrap_95_ci_percentage_points"]
        lines.append(f"| {labels[group]} | {display(a)} | {display(b)} | "
                     f"{result['delta_percentage_points']:+.2f} [{lower:+.2f}, {upper:+.2f}] |")
    for title, model, train in (("LoRA đối chứng", control, train_control), ("Step-Aware LoRA", step_aware, train_aware)):
        steps = ", ".join(f"{count} chương trình {key} bước" for key, count in sorted(train["training_step_counts"].items()))
        losses = ", ".join(f"{row['mean_logged_loss']:.4f}" for row in train["epoch_loss"])
        lines.extend([
            "", f"## {title}", "",
            f"- Phân bố mỗi epoch gồm {steps}. Có {train['unique_samples']} ID huấn luyện khác nhau.",
            f"- Train loss trung bình qua các epoch là {losses}.",
            f"- Chương trình thực thi được đạt {display(model['executed'])}.",
            f"- Tỷ lệ sinh thiếu bước trong nhóm từ 2 bước là {display(model['by_steps']['2+']['under_generation'])}.",
            f"- Tỷ lệ chạm giới hạn sinh là {display(model['hit_generation_limit'])}.",
            f"- Số chương trình chuẩn dài hơn giới hạn sinh là {train['targets_over_generation_budget']}/{train['samples_per_epoch']}.",
        ])
    interval = comparison["paired_accuracy"].get("2+", {}).get("bootstrap_95_ci_percentage_points")
    if interval and not reduced:
        if interval[0] > 0:
            conclusion = "Accuracy của nhóm từ hai bước tăng trong thử nghiệm này."
        elif interval[1] < 0:
            conclusion = "Accuracy của nhóm từ hai bước giảm trong thử nghiệm này."
        else:
            conclusion = "Khoảng tin cậy của chênh lệch accuracy nhóm từ hai bước chứa 0. Dữ liệu lượt chạy chưa đủ để kết luận chiều thay đổi."
        lines.extend(["", "## Kết luận", "", conclusion])
    (root / "bao_cao_tuan_6.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cpu", "plan", "baseline", "pilot", "lora", "final", "all"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--train-size", type=int, default=1600)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--max-prompt", type=int, default=1536)
    parser.add_argument("--new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int, help="Smoke testing only: limit each evaluation set")
    parser.add_argument("--skip-mirror", action="store_true", help="Skip the additional audit using the Hugging Face repackaging")
    args = parser.parse_args()
    if not 1 <= args.train_size <= 1600:
        parser.error("--train-size must be between 1 and 1600")
    for name in ("cpu_threads", "batch_size", "epochs", "gradient_accumulation", "max_prompt", "new_tokens"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def main():
    args = arguments()
    ensure_data(args.data)
    splits = load_data(args.data)
    cohorts = manifests(splits, args.seed)
    write_json(args.output / "manifest.json", cohorts)
    if args.phase in ("cpu", "all"):
        cpu(args, splits, cohorts)
    if args.phase == "cpu":
        return

    import torch
    from finqa_llm import Qwen

    torch.set_num_threads(args.cpu_threads)
    qwen = Qwen(args.model, args.device, args.seed)
    if args.phase in ("plan", "all"):
        inspect_plan(args, qwen, splits, cohorts)
    if args.phase == "plan":
        return
    config = {field: getattr(args, field) for field in (
        "seed", "model", "batch_size", "epochs", "train_size", "gradient_accumulation", "max_prompt", "new_tokens", "limit"
    )}
    config.update({"device": str(qwen.device), "dtype": str(qwen.dtype), "data_revision": REVISION,
                   "scoring": "official_finqa_exact"})
    config_path = args.output / "gpu_config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError("Result directory uses another model configuration. Specify a new --output.")
    write_json(config_path, config)
    if args.phase in ("baseline", "pilot", "all"):
        pilot_records = select_records(splits, cohorts["pilot_validation"])
        if args.limit:
            pilot_records = pilot_records[:args.limit]
        run_baseline(args, qwen, pilot_records)
    if args.phase == "baseline":
        return
    ranked = rankings(args, splits, cohorts)
    if args.phase in ("pilot", "all"):
        canada = select_records(splits, ["DVN/2007/page_58.pdf-2"])[0]
        diagnostics(args, qwen, pilot_records, ranked, canada)
    if args.phase in ("lora", "final", "all"):
        lora_study(args, qwen, splits, cohorts, ranked)


if __name__ == "__main__":
    main()
