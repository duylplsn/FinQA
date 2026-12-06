"""Train and compare evidence retrievers on a fixed FinQA benchmark."""
from collections import defaultdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from finqa_core import (
    REVISION, ensure_data, evidence_rows, inference_input, load_data, manifests, parse_program,
    read_json, select_records, write_json,
)
from finqa_metrics import Retriever, retrieval_summary

METHODS = ("tfidf", "supervised", "multistep")
DEPTHS = (5, 10, 15, 20)
VERSION = 1


def benchmark_ids(splits):
    holdout = manifests(splits, 42)["final_test"]
    ids = {split: [sample["id"] for sample in records] for split, records in splits.items()}
    ids["holdout"] = holdout
    if len(set(holdout)) != 827 or not set(holdout) <= set(ids["test"]):
        raise ValueError("The held-out test manifest does not match the original FinQA evaluation")
    if any(len(set(ids[split])) != len(ids[split]) for split in ("train", "validation", "test")):
        raise ValueError("Duplicate FinQA sample IDs")
    source_documents = defaultdict(set)
    for split, records in splits.items():
        source_documents[split].update(sample["filename"] for sample in records)
    for split in ("validation", "test"):
        if source_documents["train"] & source_documents[split]:
            raise ValueError(f"Matching source pages in train and {split}")
    return ids


def grouped_retrieval(records, method_ranking, k):
    groups = defaultdict(list)
    for sample in records:
        steps = len(parse_program(sample["qa"]["program"]))
        groups["all"].append(sample)
        groups["1" if steps == 1 else "2+"].append(sample)
        if steps >= 2:
            groups["2" if steps == 2 else "3+"].append(sample)
    return {group: retrieval_summary(samples, [method_ranking[s["id"]] for s in samples], k)
            for group, samples in groups.items()}



def select_configuration(validation):
    candidates = [(method, k) for method in ("supervised", "multistep") for k in (10, 15, 20)]
    method, k = max(candidates, key=lambda pair: (
        validation[pair[0]][str(pair[1])]["2+"]["full_gold_coverage"]["correct"],
        validation[pair[0]][str(pair[1])]["3+"]["full_gold_coverage"]["correct"],
        -pair[1],
    ))
    return {"method": method, "k": k, "selection_split": "validation"}



def study_retrieval(splits, ids, output, threads=3):
    output = Path(output)
    path = output / "project_rankings.json"
    config = {"version": VERSION, "data_revision": REVISION, "seed": 42, "depths": list(DEPTHS)}
    if path.is_file():
        saved = read_json(path)
        if saved["config"] == config and (output / "retrieval_by_steps.json").is_file():
            result = read_json(output / "retrieval_by_steps.json")
            selected = select_configuration(result["validation"])
            if result["selected"] != selected:
                result["selected"] = selected
                write_json(output / "retrieval_by_steps.json", result)
            return saved["rankings"], result

    validation = select_records(splits, ids["validation"])
    holdout = select_records(splits, ids["holdout"])
    records = [inference_input(s) for s in splits["train"] + splits["validation"] + holdout]
    print("Fitting baseline evidence retriever on train", flush=True)
    with threadpool_limits(limits=threads):
        baseline = Retriever(splits["train"], 42)
        ranked = {
            method: {sample["id"]: baseline.rank(sample, method)[:max(DEPTHS)] for sample in records}
            for method in ("tfidf", "supervised")
        }
        print("Fitting evidence retriever with document position and multistep supervision", flush=True)
        enhanced = Retriever(splits["train"], 42, multistep=True)
        ranked["multistep"] = {
            sample["id"]: enhanced.rank(sample, "supervised")[:max(DEPTHS)] for sample in records
        }

    validation_metrics = {
        method: {str(k): grouped_retrieval(validation, ranked[method], k) for k in DEPTHS} for method in METHODS
    }
    result = {
        "configuration": config, "selected": select_configuration(validation_metrics),
        "validation": validation_metrics,
        "holdout": {m: {str(k): grouped_retrieval(holdout, ranked[m], k) for k in DEPTHS} for m in METHODS},
    }
    write_json(path, {"config": config, "rankings": ranked})
    write_json(output / "retrieval_by_steps.json", result)
    print("Selected", result["selected"], flush=True)
    for split in ("validation", "holdout"):
        for m in METHODS:
            for k in ("15", "20"):
                values = result[split][m][k]
                print(split, m, k, {group: numbers["full_gold_coverage"] for group, numbers in values.items() if group != "1"},
                      flush=True)
    return ranked, result


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/project"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    ensure_data(args.data)
    splits = load_data(args.data)
    ids = benchmark_ids(splits)
    write_json(args.output / "benchmark_ids.json", {"revision": REVISION, "ids": ids})
    study_retrieval(splits, ids, args.output, args.threads)


if __name__ == "__main__":
    main()
