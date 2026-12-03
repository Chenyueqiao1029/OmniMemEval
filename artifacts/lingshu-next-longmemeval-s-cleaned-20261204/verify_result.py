import argparse
import json
import platform
import re
import runpy
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from run_qa import DATA_SHA, JUDGE, READER, ROOT, UPSTREAM, rows, sha_bytes, sha_file

TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "multi-session",
    "knowledge-update",
)
RANK_KEYS = (
    "ordinal", "sessionCount", "messageCount", "rankedSessionOrdinals", "normalNextSourceCount",
    "queryDigest", "historyDigest", "elapsedIndexMs", "elapsedRetrievalMs",
)


def complete(filename):
    content = rows(filename)
    expected = list(range(1, 501))
    assert sorted(r["ordinal"] for r in content) == expected, f"Coverage broken: {filename}"
    return sorted(content, key=lambda row: row["ordinal"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert sha_file(args.dataset) == DATA_SHA
    answer_file = ROOT / "runs/answers.jsonl"
    judgments_file = ROOT / "runs/judgments.jsonl"
    contexts_file = ROOT / "runs/cleaned-contexts.jsonl"
    assert json.loads((ROOT / "runs/answer-seal.json").read_text(encoding="utf-8"))["sha256"] == sha_file(answer_file)
    answers, judgments, contexts = map(complete, (answer_file, judgments_file, contexts_file))
    project = runpy.run_path(str(ROOT / "next-archive/harness/project-data.py"))["iter_projections"]
    refs = list(project(args.dataset, {"question_id", "question_type", "question", "answer",
                                        "answer_session_ids", "haystack_session_ids"}))
    assert len(refs) == 500
    category = defaultdict(Counter)
    tokens = Counter()
    seen_qids = set()
    hits_for_k = 0
    full_for_k = 0
    recall_for_k = []
    for answer, judgment, context, reference in zip(answers, judgments, contexts, refs, strict=True):
        assert answer["status"] in {"ok", "truncated"}
        assert judgment["status"] == "ok" and isinstance(judgment["label"], bool)
        assert judgment["label"] == bool(re.fullmatch(r"yes[.!]?", judgment["text"], flags=re.I))
        assert judgment["question_id"] == reference["question_id"]
        assert judgment["question_type"] == reference["question_type"]
        assert judgment["question_id"] not in seen_qids
        assert answer["query_sha256"] == context["queryDigest"] == sha_bytes(reference["question"].encode("utf-8"))
        assert answer["ranked_session_ordinals"] == context["rankedSessionOrdinals"]
        assert answer["history_sha256"] == context["historyDigest"]
        assert answer["evidence_sha256"] == sha_bytes(json.dumps(context["excerpts"], ensure_ascii=False).encode("utf-8"))
        seen_qids.add(judgment["question_id"])
        group = category[judgment["question_type"]]
        group["count"] += 1
        group["correct"] += bool(judgment["label"])
        for prefix, stage in (("answer", answer), ("judge", judgment)):
            for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                tokens[f"{prefix}_{k}"] += stage["usage"].get(k, 0)
        sessions = reference["haystack_session_ids"]
        matched = set(reference["answer_session_ids"]) & {sessions[idx] for idx in context["rankedSessionOrdinals"]}
        expected = len(set(reference["answer_session_ids"]))
        assert expected > 0
        hits_for_k += bool(matched)
        full_for_k += len(matched) == expected
        recall_for_k.append(len(matched) / expected)

    correct = sum(group["correct"] for group in category.values())
    grouped = {
        k: {
            **category[k],
            "correct": category[k]["correct"],
            "accuracy": round(100 * category[k]["correct"] / category[k]["count"], 8),
        }
        for k in TYPES
    }
    assert sum(group["count"] for group in grouped.values()) == 500
    output = {
        "date_utc": datetime.now(UTC).date().isoformat(),
        "benchmark": "LongMemEval-S, cleaned, all 500",
        "dataset_sha256": DATA_SHA,
        "upstream_prompt_commit": UPSTREAM,
        "answer_models": dict(Counter(r["model"] for r in answers)),
        "judge_models": dict(Counter(r["model"] for r in judgments)),
        "answer_backend_fingerprints": dict(Counter(str(r.get("system_fingerprint")) for r in answers)),
        "judge_backend_fingerprints": dict(Counter(str(r.get("system_fingerprint")) for r in judgments)),
        "question_count": 500, "correct": correct,
        "accuracy": round(100 * correct / 500, 8),
        "answer_truncated": sum(r["status"] != "ok" for r in answers),
        "answer_failures": 0, "judge_failures": 0,
        "abstention_count": sum(r["abstention"] for r in judgments),
        "abstention_correct": sum(r["abstention"] and r["label"] for r in judgments),
        "by_type": grouped,
        "token_usage": dict(tokens),
        "average_answer_prompt_tokens": tokens["answer_prompt_tokens"] / 500,
        "retrieval_diagnostic": {
            "k": 20,
            "hit_any": hits_for_k,
            "all_evidence": full_for_k,
            "mean_evidence_recall": statistics.mean(recall_for_k),
        },
        "python": platform.python_version(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "source_sha256": {
            name: sha_file(ROOT / name)
            for name in (
                "run_qa.py", "verify_result.py", "next-archive/memory-store.mjs",
                "next-archive/retrieval-ranking.mjs", "next-archive/harness/project-data.py",
                "next-archive/harness/retrieve-with-context.mjs", "references/run_generation.py",
                "references/evaluate_qa.py",
            )
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for path, content in ((args.output / "answers.jsonl", answers),
                          (args.output / "judgments.jsonl", judgments),
                          (args.output / "ranks.jsonl", [{k: r[k] for k in RANK_KEYS} for r in contexts])):
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for entry in content:
                print(json.dumps(entry, ensure_ascii=False), file=out)
    (args.output / "summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
