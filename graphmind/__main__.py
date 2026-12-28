"""Run the pilot from the repository root with python -m graphmind."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .cloud import PROVIDERS
from .dialogue import Conversation
from .domains import (
    ENRICHERS,
    LOADERS,
    ONTOLOGIES,
    POLICIES,
    RETRIEVERS,
    RULE_POLICIES,
    TAXONOMIES,
)
from .enrichment import enrich, summary
from .enrichment import export as export_candidates
from .knowledge import build
from .query import Index
from .relations import Relations
from .taxonomy import DIMENSIONS, expand


def session_for(index):
    domain = index.snapshot.domain
    factory = RETRIEVERS.get(domain)
    return Conversation(
        index, POLICIES[domain](), retriever=factory(index) if factory else None
    )


def chat(index, texts):
    session = session_for(index)
    print("劳动权益 · 仅供核对条文，不判断个案。")
    for text in texts:
        result = session.step(text)
        print(f"\n> {text}\n[{result.status}] {result.message}")
        if result.changed:
            print("已更正", *result.changed, "· 以本轮检索为准")
        for node in result.evidence:
            source = node.sources[0]
            print(f"  {source.locator} {node.description}\n  {source.document}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    audit = commands.add_parser("audit", help="检查领域数据，默认不写文件")
    audit.add_argument("--domain", choices=LOADERS, default="nlp")
    audit.add_argument("--output", type=Path, help="按领域和版本导出 JSON 快照")
    audit.add_argument("--tables", type=Path, help="导出节点、关系、来源和版本表")
    query = commands.add_parser("lookup", help="查名称、别名或相似候选")
    query.add_argument("term")
    query.add_argument("--domain", choices=LOADERS, default="nlp")
    retrieve = commands.add_parser(
        "retrieve", help="按图谱、稀疏向量或融合排名检索候选"
    )
    retrieve.add_argument("term")
    retrieve.add_argument("--domain", choices=RETRIEVERS, default="labor_rights")
    retrieve.add_argument(
        "--mode", choices=("graph", "vector", "hybrid", "balanced"), default="hybrid"
    )
    events = commands.add_parser(
        "events", help="按事件、规范类型和参与角色查询或导出候选图谱"
    )
    events.add_argument("--domain", choices=ONTOLOGIES, default="labor_rights")
    events.add_argument("--ontology", action="store_true")
    events.add_argument("--mode")
    events.add_argument("--action")
    events.add_argument("--predicate", action="append", default=[])
    events.add_argument("--value")
    events.add_argument("--dimension", choices=DIMENSIONS)
    events.add_argument("--limit", type=int, default=3)
    events.add_argument(
        "--output", type=Path, help="导出全量图谱，过滤条件仅影响查询示例"
    )
    extract = commands.add_parser(
        "extract", help="提取待复核的分类关系，按来源统计覆盖"
    )
    extract.add_argument("--domain", choices=ENRICHERS, default="labor_rights")
    extract.add_argument("--output", type=Path)
    taxonomy = commands.add_parser(
        "taxonomy", help="先列分类树，指定维度后展开对应实例"
    )
    taxonomy.add_argument("--domain", choices=TAXONOMIES, default="labor_rights")
    taxonomy.add_argument("--dimension", choices=DIMENSIONS)
    taxonomy.add_argument("--category")
    taxonomy.add_argument("--kind")
    taxonomy.add_argument("--limit", type=int, default=10)
    rules = commands.add_parser(
        "rules", help="导出经证据核对的公共条件、答复与引用关系"
    )
    rules.add_argument("--domain", choices=RULE_POLICIES, default="labor_rights")
    talk = commands.add_parser("chat", help="每个参数代表一轮劳动权益咨询")
    talk.add_argument("messages", nargs="+")
    analyze = commands.add_parser(
        "analyze", help="按轮重放，输出当前 5W1H 事件、条件与依据"
    )
    analyze.add_argument("--domain", choices=POLICIES, default="labor_rights")
    analyze.add_argument("messages", nargs="+")
    commands.add_parser("demo", help="演示跨领域构建、追问与更正")
    serve = commands.add_parser("serve", help="启动本机演示页，需要 fastapi 和 uvicorn")
    serve.add_argument("--port", type=int, default=8013)
    defense = commands.add_parser("defense", help="本机开题演示或导出独立 HTML 回放")
    defense.add_argument("--port", type=int, default=0, help="默认选择空闲端口")
    defense.add_argument("--export", type=Path, help="生成可直接打开的 HTML 离线回放")
    defense.add_argument("--no-browser", action="store_true")
    models = defense.add_mutually_exclusive_group()
    models.add_argument("--model", help="可选的本机 Ollama 模型名，仅按需提供改写建议")
    models.add_argument(
        "--cloud",
        choices=PROVIDERS,
        help="仅在自由提问中点击确认后调用所选云模型，可能计费",
    )
    args = parser.parse_args()
    if args.command == "defense":
        from .domains import DEMO
        from .presentation import launch

        if args.export and (args.model or args.cloud):
            parser.error("离线回放不调用模型，请移除 --model 或 --cloud")
        launch(DEMO, args)
        return
    if args.command == "serve":
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(), host="127.0.0.1", port=args.port, access_log=False)
        return
    if args.command == "demo":
        snapshots = {name: build(loader()) for name, loader in LOADERS.items()}
        for name, snap in snapshots.items():
            print(
                f"{name} · {len(snap.nodes)} 个节点，{len(snap.edges)} 条边，{len(snap.issues)} 条待核对"
            )
        hit = Index(snapshots["nlp"]).lookup("指令微调")[0]
        print("指令微调 →", hit.node.name, f"({hit.method})")
        chat(
            Index(snapshots["labor_rights"]),
            ["我手上没有劳动合同", "我没签合同", "不对，签过，但公司没给我一份"],
        )
        return
    if args.command == "chat":
        chat(Index(build(LOADERS["labor_rights"]())), args.messages)
        return
    snapshot = build(LOADERS[args.domain]())
    if args.command == "events":
        from .event_graph import export, graph
        from .ontology import model, select

        schema = ONTOLOGIES[args.domain]
        if args.ontology:
            print(json.dumps(schema.catalog(), ensure_ascii=False, indent=2))
            return
        if (
            args.limit < 1
            or (args.mode and args.mode not in schema.modes)
            or not set(args.predicate) <= schema.predicates.keys()
        ):
            parser.error("请按 --ontology 选择类型，示例数量须为正数")
        rows = tuple(enrich(snapshot, ENRICHERS[args.domain], TAXONOMIES[args.domain]))
        events = model(rows, schema)
        matches = list(
            select(
                events,
                mode=args.mode,
                action=args.action,
                predicates=args.predicate,
                target=args.value,
                path=(args.dimension,) if args.dimension else (),
            )
        )
        result = {
            "total": len(events),
            "matches": len(matches),
            "examples": [asdict(e) for e in matches[: args.limit]],
        }
        if args.output:
            data = graph(snapshot, rows, schema)
            result["directory"] = str(export(data, snapshot, args.output))
            result["stats"] = data["stats"]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command == "extract":
        rows = tuple(enrich(snapshot, ENRICHERS[args.domain], TAXONOMIES[args.domain]))
        report = (
            export_candidates(snapshot, rows, args.output)
            if args.output
            else summary(rows)
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "taxonomy" and not args.dimension:
        if args.kind or args.category:
            parser.error("请先选择维度 --dimension")
        print(json.dumps(TAXONOMIES[args.domain].tree(), ensure_ascii=False, indent=2))
        return
    if args.command in ("rules", "taxonomy"):
        index = Index(snapshot)
        rules = Relations.combine(
            Conversation(index, factory()).reviewed_rules()
            for factory in RULE_POLICIES[args.domain]
        )
        if args.command == "taxonomy":
            adapter = TAXONOMIES[args.domain]
            groups = adapter.tree()[args.dimension]
            if (
                args.limit < 1
                or (args.category and args.category not in groups)
                or (args.kind and args.kind not in groups.get(args.category, ()))
            ):
                parser.error("请按分类树选择有效的子类、关系类型与正数条数")
            mined = (
                (
                    b
                    for r in enrich(snapshot, ENRICHERS[args.domain], adapter)
                    for b in r.bindings()
                )
                if args.domain in ENRICHERS
                else ()
            )
            rows = expand(
                (*rules.bindings, *adapter.corpus(index), *mined),
                args.dimension,
                args.category,
                args.kind,
            )
            result = {
                "domain": args.domain,
                "snapshot": snapshot.version,
                "count": len(rows),
                "examples": [asdict(x) for x in rows[: args.limit]],
            }
        else:
            result = {
                "domain": args.domain,
                "snapshot": snapshot.version,
                **asdict(rules),
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "retrieve":
        engine = RETRIEVERS[args.domain](Index(snapshot))
        candidates = engine.search(args.term, mode=args.mode)
        print(json.dumps([asdict(c) for c in candidates], ensure_ascii=False, indent=2))
    elif args.command == "analyze":
        session = session_for(Index(snapshot))
        for message in args.messages:
            turn = session.step(message)
        print(json.dumps(asdict(turn), ensure_ascii=False, indent=2))
    elif args.command == "audit":
        print(snapshot.domain, snapshot.version)
        print(json.dumps(snapshot.stats, ensure_ascii=False, indent=2))
        for issue in snapshot.issues:
            print(issue.reason, issue.detail, issue.source.locator)
        if args.output:
            print(snapshot.export(args.output))
        if args.tables:
            from .pipeline import export_tables

            export_tables(snapshot, args.tables)
            print(args.tables)
    else:
        index = Index(snapshot)
        hits = index.lookup(args.term)
        if not hits:
            print("没有找到候选。")
        for hit in hits:
            print(
                f"[{hit.method} {hit.score:.3f}] {hit.node.name}  {hit.node.description}"
            )
            for edge, node in index.neighbors(hit.node.id):
                print(f"  {edge.predicate} → {node.name}（{edge.sources[0].locator}）")


if __name__ == "__main__":
    main()
