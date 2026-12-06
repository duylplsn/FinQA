"""Independently evaluate a published FinQA adapter with llama.cpp on CPU."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import re
import socket
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from finqa_core import ensure_data, evidence_rows, inference_input, load_data, load_official_evaluator, parse_program, select_records, write_json
from finqa_metrics import program_row, program_summary
from finqa_retrieval_study import benchmark_ids
from run_finqa import run_rows

BASE_REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
ADAPTER_REVISION = "6e5e8ee0981257b556bd881037aecfd9ff97e497"
SYSTEM = (
    "You answer numerical questions about a company's financial report. "
    "Return the calculation as a FinQA program using add, subtract, multiply, divide, exp, greater, "
    "table_max, table_min, table_sum, and table_average. Every operation takes two arguments. "
    "Copy numbers and percentages from the evidence. Use a constant like const_100 for a fixed multiplier, "
    "and use #0, #1, and so on to refer to preceding results. "
    "For table operations use the exact row name followed by none. Separate operations with comma and space. "
    "End with one line beginning with Program:. "
    "Example: Program: subtract(97.321, 89.123), divide(#0, 89.123)."
)


def format_table(table):
    count = max(map(len, table))
    rows = ["| " + " | ".join([cell.strip().replace("|", "\\|") for cell in row] + [""] * (count - len(row))) + " |"
            for row in table]
    return "\n".join([rows[0], "|---" + "|---" * (count - 1) + "|", *rows[1:]])


def make_prompt(sample):
    before = " ".join(sample["pre_text"])
    after = " ".join(sample["post_text"])
    question = sample["qa"]["question"]
    user = f"Text before the table:\n{before}\n\nTable:\n{format_table(sample['table'])}\n\n"
    user += f"Text after the table:\n{after}\n\nQuestion: {question}"
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def extract_program(output):
    output = re.sub(r"<think>.*?</think>", "", output, flags=re.S)
    lines = [line.strip().strip(chr(96)).strip() for line in output.strip().splitlines() if line.strip()]
    for index, line in reversed(list(enumerate(lines))):
        if line.lower().startswith("program:"):
            value = line.partition(":")[2].strip().strip(chr(96)).strip()
            if value:
                return value
            return lines[index + 1] if index + 1 < len(lines) else ""
    for line in reversed(lines):
        try:
            parse_program(line)
        except ValueError:
            continue
        return line
    return ""


@contextmanager
def llama_server(assets, output, threads, parallel):
    binary_name = "llama-server.exe" if subprocess.os.name == "nt" else "llama-server"
    binary = assets / "llama-bin" / binary_name
    model = assets / "Qwen3-4B-Q4_K_M.gguf"
    adapter = assets / "finqa_adapter.gguf"
    for file in (binary, model, adapter):
        if not file.is_file():
            raise FileNotFoundError(file)
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        port = connection.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(binary.resolve()), "--host", "127.0.0.1", "--port", str(port),
        "--model", str(model.resolve()), "--lora", str(adapter.resolve()), "--gpu-layers", "0",
        "--ctx-size", str(4096 * parallel), "--parallel", str(parallel), "--threads", str(threads),
        "--threads-batch", str(threads), "--batch-size", "1024", "--ubatch-size", "512",
    ]
    logfile = output / "reference_server.log"
    flags = subprocess.CREATE_NO_WINDOW if subprocess.os.name == "nt" else 0
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server stopped; read {logfile}")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except URLError:
                    sleep(.5)
            else:
                raise TimeoutError(f"llama-server did not start; read {logfile}")
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def completion(url, sample):
    request_body = {
        "prompt": make_prompt(sample), "temperature": 0.0, "seed": 42, "cache_prompt": True,
        "n_predict": 160, "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    request = Request(url + "/completion", data=json.dumps(request_body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=240) as response:
        data = json.load(response)
    return data["content"], bool(data.get("stopped_limit")), data.get("timings", {})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("data/reference"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/project"))
    parser.add_argument("--split", choices=("validation", "holdout"), default="holdout")
    parser.add_argument("--limit", type=int, help="Small runtime check on validation only")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and (args.split != "validation" or args.limit < 1):
        parser.error("--limit is only available for a validation smoke check")
    if args.threads <= 0 or args.parallel <= 0:
        parser.error("Thread and request counts must be positive")
    ensure_data(args.data)
    data = load_data(args.data)
    ids = benchmark_ids(data)[args.split]
    records = select_records(data, ids[:args.limit])
    records.sort(key=lambda sample: (sample["filename"], sample["id"]))
    scorer = load_official_evaluator(args.data / "official_evaluate.py")
    label = f"reference_qwen3_{args.split}"
    if args.limit is not None:
        label += f"_smoke{args.limit}"
    config = {"model": "Qwen/Qwen3-4B-GGUF", "model_revision": BASE_REVISION, "quantization": "Q4_K_M",
              "adapter": "Tanatas298/qwen3-4b-finqa-lora", "adapter_revision": ADAPTER_REVISION,
              "execution": "llama.cpp b12864, CPU", "scoring": "official_finqa_exact", "split": args.split,
              "examples": len(records)}
    write_json(args.output / f"{label}_config.json", config)

    def predict(batch):
        inputs = [inference_input(sample) for sample in batch]
        generated = pool.map(lambda item: completion(server, item), inputs)
        rows = []
        for raw, public, (output, hit, timings) in zip(batch, inputs, generated, strict=True):
            row = program_row(raw, extract_program(output), list(evidence_rows(public)), hit, official=scorer)
            row.update({"model_output": output, "timings": timings})
            rows.append(row)
        return rows

    with llama_server(args.assets, args.output, args.threads, args.parallel) as server:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            rows = run_rows(args.output, label, records, args.parallel, predict)
    summary = program_summary(rows)
    write_json(args.output / f"{label}.json", summary)
    print(label, summary["correct"], "2+ steps", summary["by_steps"]["2+"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
