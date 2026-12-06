"""Dataset handling, FinQA execution and CPU analysis."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import operator
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
SOURCE = f"https://raw.githubusercontent.com/czyssrs/FinQA/{REVISION}"
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
EXPECTED = {"train": 6251, "validation": 883, "test": 1147}
EVALUATOR = "code/evaluate/evaluate.py"
EVALUATOR_HASH = "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13"

ARITHMETIC = {
    "add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
    "divide": operator.truediv, "exp": operator.pow,
    "greater": lambda a, b: "yes" if a > b else "no",
}
TABLE_OPS = {"table_max": max, "table_min": min, "table_sum": sum, "table_average": lambda row: sum(row) / len(row)}
OPS = tuple(ARITHMETIC) + tuple(TABLE_OPS)
STEP = re.compile(r"([a-z_]+)\(\s*([^()]+?)\s*\)", re.IGNORECASE)
REFERENCE = re.compile(r"#(\d+)")
SCALAR = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download(relative, target, digest=None):
    with urlopen(f"{SOURCE}/{relative}", timeout=120) as response:
        content = response.read()
    if digest is not None and hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(target)


def ensure_data(root):
    for file in SPLITS.values():
        target = root / f"{file}.json"
        if not target.is_file():
            download(f"dataset/{file}.json", target)
    target = root / "official_evaluate.py"
    if not target.is_file():
        download(EVALUATOR, target, EVALUATOR_HASH)


def load_data(root):
    splits = {}
    for split, name in SPLITS.items():
        records = read_json(root / f"{name}.json")
        if len(records) != EXPECTED[split]:
            raise ValueError(f"{split}: expected {EXPECTED[split]} rows, found {len(records)}")
        splits[split] = records
    return splits


def inference_input(sample):
    return {
        "id": sample["id"],
        "pre_text": sample["pre_text"],
        "post_text": sample["post_text"],
        "table": sample["table"],
        "qa": {"question": sample["qa"]["question"]},
    }


def full_context(sample):
    return "\n".join(sample["pre_text"] + [" | ".join(row) for row in sample["table"]] + sample["post_text"])


def evidence_rows(sample):
    texts = sample["pre_text"] + sample["post_text"]
    rows = {f"text_{i}": line for i, line in enumerate(texts)}
    header = sample["table"][0]
    for i, row in enumerate(sample["table"]):
        if i == 0:
            text = " | ".join(row)
        else:
            values = (f"{header[j] if j < len(header) else j}: {value}" for j, value in enumerate(row[1:], 1))
            text = f"{row[0]} | " + " | ".join(values)
        rows[f"table_{i}"] = text
    return rows


def parse_program(text):
    text = text.strip()
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text.partition("\n")[2][:-3].strip()
    steps = []
    offset = 0
    while match := STEP.match(text, offset):
        op, arguments = match.groups()
        operands = re.split(r",\s+", arguments, maxsplit=1)
        if len(operands) == 1:
            operands = arguments.split(",")
        if len(operands) != 2 or not all(token.strip() for token in operands):
            raise ValueError(f"Expected two operands for {op}")
        left, right = operands
        op = op.lower()
        if op not in OPS:
            raise ValueError(f"Unknown operation {op}")
        steps.append((op, left.strip(), right.strip()))
        remaining = text[match.end():]
        if not remaining.strip():
            return steps
        separator = re.match(r"[ \t]*(?:,\s*|\n\s*)", remaining)
        if separator is None:
            break
        offset = match.end() + separator.end()
    raise ValueError("Expected a complete FinQA program")


def format_program(steps):
    return ", ".join(f"{op}({left}, {right})" for op, left, right in steps)


def number(value):
    text = str(value).strip().replace(",", "").replace("$", "").replace("\u2212", "-").strip()
    if text.startswith("const_"):
        text = text[6:]
        if text == "m1":
            text = "-1"
    scale = 0.01 if text.endswith("%") else 1.0
    text = text.removesuffix("%").strip()
    if not SCALAR.fullmatch(text):
        raise ValueError(f"Invalid number {value!r}")
    result = float(text) * scale
    if not math.isfinite(result):
        raise ValueError("Non-finite number")
    return result


def normalize_answer(value):
    text = str(value).strip().lower().strip("*").strip()
    if text in ("yes", "no"):
        return text
    units = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
             "basis point": 1.0, "bps": 1.0}
    scale = 1.0
    for unit, factor in units.items():
        text, count = re.subn(rf"\s+{unit}s?$", "", text)
        if count:
            scale = factor
            break
    try:
        result = number(text) * scale
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def execute(steps, table):
    results = []
    table_rows = {row[0]: row[1:] for row in table if row}

    def operand(token):
        if match := REFERENCE.fullmatch(token):
            position = int(match[1])
            if position >= len(results) or isinstance(results[position], str):
                raise ValueError(f"Invalid numeric reference {token}")
            return results[position]
        return number(token)

    for op, left, right in steps:
        if op in TABLE_OPS:
            if right.lower() != "none" or not table_rows.get(left):
                raise ValueError(f"Invalid table operation on {left!r}")
            result = TABLE_OPS[op]([number(cell.split("(")[0]) for cell in table_rows[left]])
        else:
            result = ARITHMETIC[op](operand(left), operand(right))
        if not isinstance(result, str) and (isinstance(result, complex) or not math.isfinite(result)):
            raise ValueError("Non-finite or complex result")
        results.append(result)
    if not results:
        raise ValueError("Empty program")
    final = results[-1]
    return round(final, 5) if not isinstance(final, str) else final


def matches(prediction, reference, rel_tol=1e-5, abs_tol=1e-5):
    if prediction is None or reference is None:
        return False
    if isinstance(prediction, str) or isinstance(reference, str):
        return prediction == reference
    return math.isclose(prediction, reference, rel_tol=rel_tol, abs_tol=abs_tol)


def annotated_steps(sample):
    return len(sample["qa"]["steps"])


def step_group(count):
    return "3+" if count >= 3 else str(count)


def stats(numerator, denominator):
    return {"correct": numerator, "total": denominator, "rate": numerator / denominator if denominator else None}


def eda(splits):
    summaries, keys, ids = {}, {}, {}
    for name, records in splits.items():
        fields = ("question", "pre_text", "table", "post_text", "program", "exe_ans")
        missing = dict.fromkeys(fields, 0)
        counts, hashes, identifiers = Counter(), set(), set()
        program_counts = Counter()
        for sample in records:
            qa = sample["qa"]
            fields_to_check = {field: sample.get(field, qa.get(field)) for field in fields}
            for field, value in fields_to_check.items():
                missing[field] += value is None or value == "" or value == []
            data = [fields_to_check[field] for field in fields[:4]]
            hashes.add(hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).digest())
            identifiers.add(sample["id"])
            counts[annotated_steps(sample)] += 1
            program_counts[len(parse_program(qa["program"]))] += 1
        keys[name], ids[name] = hashes, identifiers
        summaries[name] = {"samples": len(records), "missing": missing,
                           "duplicate_ids": len(records) - len(identifiers),
                           "duplicate_inputs": len(records) - len(hashes),
                           "steps_annotated": dict(sorted(counts.items())),
                           "steps_program": dict(sorted(program_counts.items()))}
    total = sum(row["samples"] for row in summaries.values())
    short = sum(sum(row["steps_annotated"].get(n, 0) for n in (1, 2)) for row in summaries.values())
    example = next(s for s in splits["train"] if s["id"] == "ADI/2009/page_49.pdf-1")
    return {
        "splits": summaries, "samples": total,
        "duplicate_inputs_within_splits": stats(sum(r["duplicate_inputs"] for r in summaries.values()), total),
        "cross_split_overlaps": {f"{a}/{b}": {"ids": len(ids[a] & ids[b]), "inputs": len(keys[a] & keys[b])}
                                 for a, b in combinations(splits, 2)},
        "one_or_two_steps": stats(short, total), "three_or_more_steps": stats(total - short, total),
        "answer_representation_example": {k: example["qa"][k] for k in ("question", "answer", "exe_ans", "program")},
    }


def load_official_evaluator(evaluator_path):
    if hashlib.sha256(evaluator_path.read_bytes()).hexdigest() != EVALUATOR_HASH:
        raise ValueError("The downloaded evaluator does not match the pinned FinQA source")
    spec = importlib.util.spec_from_file_location("official_finqa_evaluator", evaluator_path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    return official


def official_audit(records, evaluator_path):
    official = load_official_evaluator(evaluator_path)
    rows = []
    for sample in records:
        qa = sample["qa"]
        gold = qa["exe_ans"]
        program = qa["program"]
        failed, result = official.eval_program(official.program_tokenization(program), sample["table"])
        try:
            local = execute(parse_program(program), sample["table"])
            error = None
        except (ValueError, ArithmeticError) as exc:
            local, error = None, str(exc)
        rows.append({
            "id": sample["id"], "gold": gold, "program": program, "official_result": result,
            "official_executed": not failed, "official_exact": not failed and result == gold,
            "official_tolerance": not failed and matches(result, gold), "local_error": error,
            "local_result": local, "local_agreement": not failed and result == local,
        })
    return {
        key: stats(sum(r[key] for r in rows), len(rows))
        for key in ("official_executed", "official_exact", "official_tolerance", "local_agreement")
    }, rows


def manifests(splits, seed):
    validation = splits["validation"]
    test_order = random.Random(seed + 1).sample(splits["test"], len(splits["test"]))
    train_order = random.Random(seed + 2).sample(splits["train"], 1600)
    ordered = {
        "pilot_validation": random.Random(seed).sample(validation, 30),
        "tune_validation": random.Random(seed + 3).sample(validation, 160),
        "pilot_test": test_order[:120],
        "retrieval_test": test_order[120:320],
        "final_test": test_order[320:],
        "train_1600": train_order,
    }
    return {name: [s["id"] for s in records] for name, records in ordered.items()}


def select_records(splits, ids):
    indexed = {s["id"]: s for records in splits.values() for s in records}
    return [indexed[key] for key in ids]
