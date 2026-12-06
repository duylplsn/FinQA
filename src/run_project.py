"""Run the end-to-end FinQA study on a prespecified holdout."""
from argparse import ArgumentParser
from pathlib import Path

from finqa_core import (
    REVISION, ensure_data, inference_input, load_data, load_official_evaluator, manifests, read_json, select_records, write_json,
)
from finqa_metrics import paired_accuracy, program_row, program_summary
from finqa_retrieval_study import benchmark_ids, study_retrieval
from run_finqa import run_rows

MODELS = ("zero_shot_program", "full_uniform", "full_step_aware")
GROUPS = ("1", "2", "3+", "2+")


def evaluate(args, qwen, records, ranking, depth, label, official, beams=1):
    def predict(batch):
        questions = [inference_input(sample) for sample in batch]
        prompts = [qwen.program_prompt(q, ranking[q["id"]][:depth], args.max_prompt) for q in questions]
        evidence = [keys for _, keys in prompts]
        outputs = qwen.generate_programs([tokens for tokens, _ in prompts], args.new_tokens, questions, evidence, beams=beams)
        return [program_row(s, raw, keys, limit, len(tokens), official=official)
                for s, (tokens, keys), (raw, limit) in zip(batch, prompts, outputs, strict=True)]

    rows = run_rows(args.output, label, records, args.batch_size, predict)
    report = program_summary(rows)
    write_json(args.output / f"{label}.json", report)
    print(label, report["correct"], "2+ steps", report["by_steps"]["2+"]["accuracy"], flush=True)
    return rows, report


def train_study(args, splits, ids, rankings, retrieval):
    import torch
    from finqa_llm import Qwen, train_adapter

    torch.set_num_threads(args.threads)
    qwen = Qwen(args.model, args.device, 42, compact=True)
    k = retrieval["selected"]["k"]
    method = retrieval["selected"]["method"]
    ranked = rankings[method]
    config = {
        "revision": REVISION, "scoring": "official_finqa_exact", "model": args.model,
        "device": str(qwen.device), "dtype": str(qwen.dtype),
        "training_size": args.train_size, "epochs": args.epochs, "accumulation": args.accumulation,
        "k": k, "retriever": method, "max_prompt": args.max_prompt,
        "new_tokens": args.new_tokens, "limit": args.limit, "batch_size": args.batch_size,
    }
    config_file = args.output / "project_config.json"
    if config_file.is_file() and read_json(config_file) != config:
        raise ValueError("Existing output has a different configuration. Use a new --output directory.")
    write_json(config_file, config)
    test = select_records(splits, ids["holdout"])
    dev = select_records(splits, manifests(splits, 42)["tune_validation"])
    training = select_records(splits, ids["train"][:args.train_size])
    if args.limit:
        test, dev = test[:args.limit], dev[:args.limit]

    adapters = {"zero_shot_program": None}
    for label, step_aware in (("full_uniform", False), ("full_step_aware", True)):
        adapters[label], _ = train_adapter(
            qwen, training, ranked, args.output / label, step_aware=step_aware, epochs=args.epochs, k=k,
            max_prompt=args.max_prompt, new_tokens=args.new_tokens, seed=42, accumulation=args.accumulation,
            full_data=True,
        )
    official = load_official_evaluator(args.data / "official_evaluate.py")

    # Finalize decoding and model selection before any holdout generation.
    dev_scores = {}
    for model in MODELS[1:]:
        qwen.load(adapters[model])
        dev_scores[model] = {beams: evaluate(args, qwen, dev, ranked, k, f"dev_{model}_beam{beams}", official, beams)[1]
                             for beams in (1, 3)}

    def dev_key(metrics, beams):
        return metrics["by_steps"]["2+"]["accuracy"]["correct"], metrics["correct"]["correct"], -beams

    chosen_beams = {model: max(scores, key=lambda b: dev_key(scores[b], b)) for model, scores in dev_scores.items()}
    winner = max(chosen_beams, key=lambda model: dev_key(dev_scores[model][chosen_beams[model]], chosen_beams[model]))
    selection = {"selected_model": winner, "beams": chosen_beams, "selection_split": "validation",
                 "criterion": "exact execution success on questions with 2+ operations, then overall, then fewer beams",
                 "retained_test_ids": [s["id"] for s in test]}
    write_json(args.output / "validation_selection.json", selection)

    runs = {}
    results = {}
    for model in MODELS:
        qwen.load(adapters[model])
        results[model], runs[model] = evaluate(
            args, qwen, test, ranked, k, f"holdout_{model}", official, chosen_beams.get(model, 1),
        )
    comparisons = {
        "uniform_to_step_aware": paired_accuracy(results["full_uniform"], results["full_step_aware"], 42),
        "zero_shot_to_selected": paired_accuracy(results["zero_shot_program"], results[winner], 42),
    }
    write_json(args.output / "project_results.json", {
        "selection": selection, "retrieval": retrieval["selected"], "scoring": "official_finqa_exact",
        "holdout": runs, "comparisons": comparisons,
        "smoke": args.limit is not None or args.train_size < 6251,
    })


def show(stat):
    rate = stat["rate"]
    return f"{stat['correct']}/{stat['total']} ({rate:.2%})" if rate is not None else "—"


def write_report(root):
    retrieval = read_json(root / "retrieval_by_steps.json")
    selected = retrieval["selected"]
    lines = [
        "# Báo cáo thực nghiệm dự án FinQA",
        "",
        "Mục tiêu là độ chính xác thực thi khoảng 65–70%, ưu tiên truy xuất đủ dữ kiện và suy luận từ hai bước.",
        "Các cấu hình sử dụng cùng 827 ID test. Cấu hình được chọn trên validation.",
        "Khi suy luận, mô hình nhận câu hỏi và dữ liệu tài chính. Evaluator FinQA gốc so khớp kết quả với exe_ans.",
        "",
        "## Truy xuất bằng chứng",
        "",
        "| Cấu hình | K | Đủ bằng chứng, mọi câu | Đủ bằng chứng, từ 2 bước | Đủ bằng chứng, từ 3 bước |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    pairs = [("tfidf", 15), ("supervised", 15), ("multistep", 15)]
    if (selected["method"], selected["k"]) not in pairs:
        pairs.append((selected["method"], selected["k"]))
    for model, k in pairs:
        scores = retrieval["holdout"][model][str(k)]
        lines.append(f"| {model} | {k} | " + " | ".join(
            show(scores[g]["full_gold_coverage"]) for g in ("all", "2+", "3+")
        ) + " |")
    lines.extend(["", "## Suy luận và thực thi", ""])
    path = root / "project_results.json"
    if path.is_file():
        result = read_json(path)
        if result["smoke"]:
            lines.append("Bảng bên dưới ghi kết quả kiểm thử kỹ thuật trên tập rút gọn.")
        lines.extend([
            "",
            "| Mô hình | Tất cả | 1 bước | 2 bước | Từ 3 bước | Từ 2 bước |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for model, metrics in result["holdout"].items():
            values = [show(metrics["correct"])] + [show(metrics["by_steps"][g]["accuracy"]) for g in GROUPS]
            lines.append(f"| {model} | " + " | ".join(values) + " |")
        lines.extend(["", "### Phân tích lỗi nhiều bước", ""])
        for model, metrics in result["holdout"].items():
            lines.append(f"- {model} sinh thiếu bước ở {show(metrics['by_steps']['2+']['under_generation'])} câu từ hai bước.")
        effect = result["comparisons"]["uniform_to_step_aware"].get("2+")
        if effect:
            lo, hi = effect["bootstrap_95_ci_percentage_points"]
            lines.append(f"- Chênh lệch Step-Aware ở nhóm từ hai bước là {effect['delta_percentage_points']:+.2f} "
                         f"điểm phần trăm, khoảng tin cậy bootstrap 95% từ {lo:+.2f} đến {hi:+.2f}.")
        if not result["smoke"]:
            winner = result["selection"]["selected_model"]
            score = result["holdout"][winner]["correct"]["rate"]
            outcome = "đạt ít nhất 65%" if score >= .65 else "còn dưới 65%"
            lines.extend(["", f"Cấu hình được chọn trên validation đạt {score:.2%} trên test và {outcome}."])
    else:
        lines.append("Đã đo độ phủ bằng chứng. Kết quả end-to-end của Qwen LoRA đang chờ lượt huấn luyện và đánh giá đầy đủ.")
    reference = root / "reference_qwen3_holdout.json"
    if reference.is_file():
        metrics = read_json(reference)
        lines.extend(["", "## Mốc đối chứng từ checkpoint công khai", "",
                      "Qwen3-4B có adapter FinQA công khai và chạy bằng trọng số nền Q4 trên CPU.",
                      f"Accuracy thực thi trên cùng 827 ID đạt {show(metrics['correct'])}. "
                      f"Nhóm từ hai bước đạt {show(metrics['by_steps']['2+']['accuracy'])}."])
    (root / "bao_cao_du_an.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("retrieve", "train", "report", "all"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/project"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--train-size", type=int, default=6251)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-prompt", type=int, default=1536)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Smoke test limit for validation and holdout. Use a separate output directory.")
    args = parser.parse_args()
    for key in ("threads", "train_size", "epochs", "accumulation", "batch_size", "max_prompt", "new_tokens"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.train_size > 6251 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid training or smoke test size")
    if args.phase == "report":
        write_report(args.output)
        return
    ensure_data(args.data)
    splits = load_data(args.data)
    ids = benchmark_ids(splits)
    write_json(args.output / "benchmark_ids.json", {"revision": REVISION, "ids": ids})
    ranked, metrics = study_retrieval(splits, ids, args.output, args.threads)
    if args.phase in ("train", "all"):
        train_study(args, splits, ids, ranked, metrics)
    write_report(args.output)


if __name__ == "__main__":
    main()
