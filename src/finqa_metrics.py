"""TF-IDF baseline, learned evidence ranking, and evaluation metrics."""
from collections import Counter
from itertools import chain
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from finqa_core import (
    annotated_steps, evidence_rows, execute, format_program, matches, normalize_answer, parse_program, stats, step_group,
)

WORD = re.compile(r"\b\w+\b", re.UNICODE)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
DIGIT = re.compile(r"\d+(?:\.\d+)?")


CAPTION = re.compile(r"\b(?:following|summari[sz]\w*|in millions|in thousands|as follows|shown below|sets forth)\b")
FINANCIAL_TERMS = re.compile(r"\b(?:assets|revenue|liabilit\w*|income|cash|debt|expens\w*|shares|balance|operat\w*)\b")


class Retriever:
    def __init__(self, train, seed, multistep=False):
        self.multistep = multistep
        corpus = dict.fromkeys(chain.from_iterable(evidence_rows(sample).values() for sample in train))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.float32,
                                         token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        self.vectorizer.fit(corpus)
        self.idf = dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_)) if multistep else {}
        self.model = HistGradientBoostingClassifier(max_iter=110, learning_rate=0.10, max_leaf_nodes=23,
                                                    l2_regularization=0.3, random_state=seed)
        features, targets, weights = [], [], []
        for sample in train:
            candidates, matrix = self.features(sample)
            gold = set(sample["qa"]["gold_inds"])
            labels = [int(key in gold) for key in candidates]
            positives = sum(labels)
            negatives = len(labels) - positives
            if positives and negatives:
                features.append(matrix)
                targets.extend(labels)
                weight = 1.0
                if self.multistep and annotated_steps(sample) >= 2:
                    weight = 2.0
                weights.extend(weight * (0.5 / positives if target else 0.5 / negatives) for target in labels)
        self.model.fit(np.concatenate(features), targets, sample_weight=np.array(weights) * len(targets) / len(features))

    def features(self, sample):
        question = sample["qa"]["question"].lower()
        candidates = evidence_rows(sample)
        matrix = self.vectorizer.transform([question, *candidates.values()])
        similarity = (matrix[1:] @ matrix[0].T).toarray().ravel()
        words = set(WORD.findall(question))
        years = set(YEAR.findall(question))
        numeric = set(DIGIT.findall(question)) - years
        features = []
        for (key, text), cosine in zip(candidates.items(), similarity):
            text = text.lower()
            tokens = set(WORD.findall(text))
            label = text.split(" | ", 1)[0] if key.startswith("table_") else text
            label_words = set(WORD.findall(label))
            candidate_numbers = DIGIT.findall(text)
            candidate_years = set(YEAR.findall(text))
            features.append((
                cosine, len(words & tokens) / max(1, len(words)),
                len(words & label_words) / max(1, len(label_words)),
                len(words & label_words), len(years & candidate_years),
                len(years - candidate_years), len(numeric & set(candidate_numbers)),
                len(tokens), len(candidate_numbers), key.startswith("table_"),
                key == "table_0", "%" in question and "%" in text,
            ))
        if self.multistep:
            extra = self.context_features(sample, candidates, question, similarity)
            features = [base + context for base, context in zip(features, extra, strict=True)]
        return candidates, np.asarray(features, dtype=np.float32)

    def context_features(self, sample, candidates, question, similarity):
        terms = set(WORD.findall(question)) - ENGLISH_STOP_WORDS
        stems = {word[:5] for word in terms if len(word) >= 5}
        weighted = {word: self.idf.get(word, 1.0) for word in terms}
        total_weight = sum(weighted.values()) or 1
        pre_count = len(sample["pre_text"])
        text_count = pre_count + len(sample["post_text"])
        features = []
        for position, (key, text) in enumerate(candidates.items()):
            text = text.lower()
            tokens = set(WORD.findall(text))
            label = text.split(" | ", 1)[0]
            label_words = set(WORD.findall(label))
            is_text = position < text_count
            is_pre = is_text and position < pre_count
            table_distance = pre_count - position if is_pre else position - pre_count + 1
            nearby = ()
            if is_text:
                start = 0 if is_pre else pre_count
                end = pre_count if is_pre else text_count
                nearby = similarity[max(start, position - 2):min(end, position + 3)]
            features.append((
                sum(weighted[word] for word in terms & tokens) / total_weight,
                sum(weighted[word] for word in terms & label_words) / total_weight,
                len(stems & {word[:5] for word in label_words if len(word) >= 5}),
                bool(CAPTION.search(text)), bool(FINANCIAL_TERMS.search(text)),
                is_pre, table_distance if is_text else 0, position if is_text else position - text_count,
                max(nearby, default=0.0), len(text), len(label),
                len(re.findall(r"\d", text)) / max(1, len(text)),
                len(set(YEAR.findall(question))), "from" in question and "to" in question,
            ))
        return features

    def rank(self, sample, method):
        candidates, features = self.features(sample)
        if method == "tfidf":
            scores = features[:, 0]
        elif method == "supervised":
            scores = self.model.predict_proba(features)[:, 1]
        else:
            raise ValueError(f"Invalid retrieval method {method}")
        indexes = np.argsort(-scores, kind="stable")
        candidate_ids = list(candidates)
        return [candidate_ids[i] for i in indexes]


def retrieval_summary(records, rankings, k):
    groups = [(set(s["qa"]["gold_inds"]), set(rank[:k])) for s, rank in zip(records, rankings, strict=True)]
    return {
        "full_gold_coverage": stats(sum(gold <= found for gold, found in groups), len(groups)),
        "evidence_recall_micro": stats(sum(len(gold & found) for gold, found in groups), sum(len(g) for g, _ in groups)),
    }


def program_row(sample, output, evidence, hit_limit=False, prompt_tokens=None, ungrounded_error=None, *, official=None):
    qa = sample["qa"]
    gold_steps = parse_program(qa["program"])
    predicted_steps, value, error = None, None, ungrounded_error
    evidence_set = set(evidence)
    try:
        predicted_steps = parse_program(output)
        if error is None:
            visible_table = [row for index, row in enumerate(sample["table"]) if f"table_{index}" in evidence_set]
            if official is None:
                value = execute(predicted_steps, visible_table)
            else:
                tokens = official.program_tokenization(format_program(predicted_steps))
                invalid, result = official.eval_program(tokens, sample["table"])
                if invalid:
                    raise ValueError("FinQA evaluator rejected program")
                value = result
    except (ValueError, ArithmeticError) as exc:
        error = error or str(exc)

    gold_count = len(gold_steps)
    predicted_count = len(predicted_steps) if predicted_steps else None
    gold_answer = qa["exe_ans"]
    gold_evidence = sorted(qa["gold_inds"])
    missing_evidence = sorted(set(gold_evidence) - evidence_set)
    correct = value is not None and value == gold_answer
    same_operations = predicted_steps is not None and [s[0] for s in predicted_steps] == [s[0] for s in gold_steps]
    error_type = None
    if not correct:
        if predicted_count is None:
            error_type = "invalid_program"
        elif predicted_count != gold_count:
            error_type = "too_few_steps" if predicted_count < gold_count else "too_many_steps"
        elif not same_operations:
            error_type = "wrong_operations"
        elif error:
            error_type = "execution_or_validation_error"
        elif predicted_steps == gold_steps:
            error_type = "reference_rounding_or_annotation"
        else:
            error_type = "wrong_operands_or_references"

    return {
        "id": sample["id"], "question": qa["question"], "gold_program": qa["program"],
        "gold_answer": gold_answer, "prediction": output, "result": value,
        "executed": error is None, "evaluation_error": error, "exact": value is not None and value == gold_answer,
        "correct": correct, "tolerance_agreement": matches(value, gold_answer), "program_exact": predicted_steps == gold_steps,
        "gold_steps": gold_count, "predicted_steps": predicted_count,
        "same_operations": same_operations, "error_type": error_type,
        "evidence_ids": evidence, "gold_evidence_ids": gold_evidence,
        "missing_evidence_ids": missing_evidence, "full_evidence": not missing_evidence,
        "hit_generation_limit": hit_limit, "prompt_tokens": prompt_tokens,
    }


def program_summary(rows):
    incorrect = [r for r in rows if not r["correct"]]
    full_evidence_errors = [r for r in incorrect if r["full_evidence"]]
    summary = {
        key: stats(sum(r[key] for r in rows), len(rows))
        for key in ("correct", "exact", "executed", "program_exact", "full_evidence", "hit_generation_limit")
    }
    summary["by_steps"] = {}
    for group in ("1", "2", "3+", "2+"):
        selected = [r for r in rows if (r["gold_steps"] >= 2 if group == "2+" else step_group(r["gold_steps"]) == group)]
        summary["by_steps"][group] = {
            "accuracy": stats(sum(r["correct"] for r in selected), len(selected)),
            "under_generation": stats(sum(r["predicted_steps"] is not None and r["predicted_steps"] < r["gold_steps"]
                                          for r in selected), len(selected)),
        }
    summary["gold_step_distribution"] = dict(Counter(r["gold_steps"] for r in rows))
    summary["predicted_step_distribution"] = dict(Counter(r["predicted_steps"] or "invalid" for r in rows))
    summary["error_counts"] = dict(Counter(r["error_type"] for r in incorrect))
    summary["length_errors"] = dict(Counter(
        "invalid" if r["predicted_steps"] is None else
        "fewer" if r["predicted_steps"] < r["gold_steps"] else
        "more" if r["predicted_steps"] > r["gold_steps"] else "equal"
        for r in incorrect
    ))
    summary["full_evidence_errors"] = {
        "total": len(full_evidence_errors),
        "different_operation_sequence": sum(not r["same_operations"] for r in full_evidence_errors),
        "same_operation_sequence": sum(r["same_operations"] for r in full_evidence_errors),
        "details": dict(Counter(r["error_type"] for r in full_evidence_errors)),
    }
    return summary


def direct_row(sample, output):
    qa = sample["qa"]
    prediction = normalize_answer(output)
    answer = normalize_answer(qa["answer"])
    return {
        "id": sample["id"], "question": qa["question"], "prediction": output,
        "written_answer": qa["answer"], "exe_ans": qa["exe_ans"], "unparsed": prediction is None,
        "written_correct": matches(prediction, answer, rel_tol=1e-3, abs_tol=1e-4),
        "execution_reference_correct": prediction is not None and prediction == qa["exe_ans"],
    }


def paired_accuracy(control, treatment, seed):
    if [r["id"] for r in control] != [r["id"] for r in treatment]:
        raise ValueError("Paired comparison requires identical sample IDs in order")
    rng = np.random.default_rng(seed)
    result = {}
    for group in ("all", "1", "2", "3+", "2+"):
        differences = np.asarray([
            int(after["correct"]) - int(before["correct"]) for before, after in zip(control, treatment)
            if group == "all" or (before["gold_steps"] >= 2 if group == "2+" else step_group(before["gold_steps"]) == group)
        ])
        n = len(differences)
        if not n:
            continue
        wins = int((differences == 1).sum())
        losses = int((differences == -1).sum())
        resampled = rng.multinomial(n, [losses / n, (n - wins - losses) / n, wins / n], size=4000)
        rates = (resampled[:, 2] - resampled[:, 0]) / n
        result[group] = {
            "total": n, "improved": wins, "regressed": losses,
            "delta_percentage_points": float(100 * differences.mean()),
            "bootstrap_95_ci_percentage_points": (100 * np.percentile(rates, [2.5, 97.5])).tolist(),
        }
    return result
