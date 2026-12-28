"""Compare bounded model selections on the labor holdout. Offline unless --live."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from graphmind.cloud import PROVIDERS, CloudError, CloudModel
from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_search import make_retriever
from graphmind.knowledge import build
from graphmind.query import Index
from graphmind.selection import build_messages, parse_selection

from .labor_retrieval import ROOT, article_key, checksum
from .ranking_comparison import HOLDOUT, INPUTS, _load

MODES = ("vector", "balanced")
SMOKE = ("H08", "H26")


def prepare(limit):
    """Freeze both candidate lists before the first API call."""
    snapshot = build(dataset())
    index = Index(snapshot)
    suite = _load(HOLDOUT, index)
    items = {q["id"]: q for q in suite["queries"] if q["split"] == "natural"}
    if not 1 <= limit <= len(items):
        raise ValueError("题数超出范围")
    engine = make_retriever(index)
    rows, prompts = [], {}
    for qid in list(dict.fromkeys((*SMOKE, *items)))[:limit]:
        item = items[qid]
        for mode in MODES:
            hits = engine.search(item["query"], limit=3, mode=mode)
            ids = [article_key(c.node) for c in hits]
            if hits:
                # No labels, ranks, internal node IDs, mode or provider in the prompt.
                prompts[qid, mode] = build_messages(
                    item["query"],
                    [(c.node.name, c.node.description[:500]) for c in hits],
                )
            rows.append(
                {
                    "id": qid,
                    "mode": mode,
                    "gold": item["gold"],
                    "candidates": ids,
                    "original_hit": bool(set(ids[:1]).intersection(item["gold"])),
                    "available": bool(set(ids).intersection(item["gold"])),
                    "results": {},
                }
            )
    files = (
        *INPUTS,
        "graphmind/cloud.py",
        "graphmind/selection.py",
        "evaluation/model_comparison.py",
    )
    return {
        "snapshot": snapshot.version,
        "suite_sha256": suite["suite_sha256"],
        "inputs_sha256": {name: checksum(ROOT / name) for name in files},
        "scope": "模拟问句法条单选。H08、H26 为预选演示题，只有全量结果可用于描述这 40 题。空候选、弃答和无效选择均计未命中。服务失败不计为答错，停止该服务并取消该服务的成绩。",
        "questions": limit,
        "calls_per_provider": len(prompts),
        "rows": rows,
    }, prompts


def select(client, messages, row):
    start = time.monotonic()
    try:
        reply = client.complete(messages, max_tokens=64)
    except CloudError as exc:
        return {
            "status": "error",
            "error": exc.code,
            "latency_ms": round((time.monotonic() - start) * 1000),
        }
    pos = parse_selection(reply.text, len(row["candidates"]))
    selected = row["candidates"][pos - 1] if pos else None
    return {
        "status": "invalid" if pos is None else "selected" if pos else "abstained",
        "model": reply.model,
        "selected": selected,
        "hit": selected in row["gold"],
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "latency_ms": round((time.monotonic() - start) * 1000),
    }


def summarize(rows, name, failed):
    results = [row["results"][name] for row in rows]
    calls = [r for r in results if "latency_ms" in r]
    replies = [r for r in calls if r["status"] != "error"]
    summary = {
        "calls": len(calls),
        "status_counts": dict(Counter(r["status"] for r in results)),
        "models": sorted({r["model"] for r in replies}),
        "mean_latency_ms": round(
            sum(r["latency_ms"] for r in replies) / len(replies), 1
        )
        if replies
        else None,
        "usage_missing": sum(
            r["input_tokens"] is None or r["output_tokens"] is None for r in replies
        ),
        "input_tokens": sum(r["input_tokens"] or 0 for r in replies),
        "output_tokens": sum(r["output_tokens"] or 0 for r in replies),
        "score": None,
    }
    if not failed:
        hits = sum(r["hit"] for r in results)
        summary["score"] = {
            "hits": hits,
            "rate": round(hits / len(results), 6),
            "gains": [
                r["id"]
                for r, s in zip(rows, results)
                if not r["original_hit"] and s["hit"]
            ],
            "losses": [
                r["id"]
                for r, s in zip(rows, results)
                if r["original_hit"] and not s["hit"]
            ],
        }
    return summary


def evaluate(report, prompts, clients):
    """Stop a failing provider without retry. Preserve the other arm's results."""
    errors = {}
    for row in report["rows"]:
        for name, client in clients.items():
            if name in errors:
                result = {"status": "not_run"}
            elif not row["candidates"]:
                result = {"status": "empty", "hit": False}
            else:
                result = select(client, prompts[row["id"], row["mode"]], row)
                if result["status"] == "error":
                    errors[name] = result["error"]
            row["results"][name] = result
    report["status"] = "incomplete" if errors else "complete" if clients else "dry_run"
    report["errors"] = errors
    report["summary"] = {}
    for mode in MODES:
        rows = [r for r in report["rows"] if r["mode"] == mode]
        report["summary"][mode] = {
            "n": len(rows),
            "original_hits": sum(r["original_hit"] for r in rows),
            "top3_hits": sum(r["available"] for r in rows),
            "providers": {
                name: summarize(rows, name, name in errors) for name in clients
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="发送固定模拟问句与候选原文，可能计费"
    )
    parser.add_argument("--provider", choices=("both", *PROVIDERS), default="both")
    parser.add_argument(
        "--limit", type=int, default=2, help="默认 H08、H26 两题，全量 40"
    )
    parser.add_argument("--output", type=Path, help="保存逐题 JSON，必须使用新文件")
    args = parser.parse_args()
    if not 1 <= args.limit <= 40:
        parser.error("--limit 必须为 1 到 40")
    if args.output and (args.output.exists() or args.output.suffix != ".json"):
        parser.error("请指定尚未创建的 .json 文件")
    providers = PROVIDERS if args.provider == "both" else [args.provider]
    clients = {}
    if args.live:
        for name in providers:
            try:
                clients[name] = CloudModel(name)
            except ValueError:
                parser.error(f"{name} 密钥或模型配置缺失或无效，未发出请求")
    report, prompts = prepare(args.limit)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluate(report, prompts, clients)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("rows", "inputs_sha256")},
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
