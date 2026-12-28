"""Portable demonstration. No site packages, external assets or stored conversations."""

import json
import webbrowser
from collections import Counter
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .domains import (
    COMPARISONS,
    DIALOGUE_REPORTS,
    ENRICHERS,
    INTENT_REPORTS,
    LOADERS,
    ONTOLOGIES,
    PROMPTS,
    RETRIEVERS,
    TAXONOMIES,
)
from .enrichment import compact, enrich
from .knowledge import build
from .ontology import model as model_events
from .query import Index
from .session import respond

ROOT = Path(__file__).resolve().parent


def replay(index, retriever, steps):
    messages = []
    rows = []
    for label, text in steps:
        messages.append(text)
        packet = respond(index, retriever, messages)
        turn = packet.pop("current")
        if turn.status not in ("references", "clarify", "recorded"):
            raise ValueError(f"演示用例需复核，步骤为 {label}")
        packet.pop("history")
        rows.append(dict(packet, label=label, question=text, current=asdict(turn)))
    return rows


def results(index, directory):
    # Only score reports linked to this exact public snapshot can appear here.
    output = {}
    for key, name in (
        ("ranking", COMPARISONS.get(index.snapshot.domain)),
        ("dialogue", DIALOGUE_REPORTS.get(index.snapshot.domain)),
        ("intent", INTENT_REPORTS.get(index.snapshot.domain)),
    ):
        if not name:
            continue
        path = directory / name
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["snapshot"] != index.snapshot.version:
            continue
        if key == "intent":
            # 只展示当前快照的离线基线，不从实验目录自动载入任何云端输出。
            if report.get("live") is False:
                output[key] = report["rules"]["all"]
        elif key == "dialogue":
            output[key] = report["summary"]
        else:
            output[key] = {
                group: report[group]["scores"]["natural"]
                for group in ("development", "holdout")
            }
    return output


def render(
    index, retriever, demo, *, live=False, workbench=False, model=None, cloud=None
):
    snapshot = index.snapshot
    if demo.DOMAIN != snapshot.domain:
        raise ValueError("演示与图谱领域不匹配")
    graph = index.topology()
    # Keep unreviewed evidence separate from dialogue and the base topology.
    adapter = ENRICHERS.get(snapshot.domain)
    rows = (
        tuple(enrich(snapshot, adapter, TAXONOMIES[snapshot.domain])) if adapter else ()
    )
    mined = compact(rows)
    by_source = {}
    ontology = ONTOLOGIES.get(snapshot.domain)
    if ontology:
        for event in model_events(rows, ontology):
            by_source.setdefault(event.source, []).append(asdict(event))
    for node in graph["nodes"]:
        original = index.nodes[node.pop("id")]
        if parts := mined["fragments"].get(original.id):
            node["evidence"] = {
                "body": original.description,
                "locator": original.sources[0].locator,
                "parts": parts,
                "events": by_source.get(original.id, []),
                "version": original.sources[0].version,
                "url": original.sources[0].document,
            }
        if original.aliases:
            node["aliases"] = original.aliases
    cases = [
        {"name": name, "title": title, "rows": replay(index, retriever, steps)}
        for name, title, steps in demo.SCENARIOS
    ]
    payload = {
        "domain": demo.DOMAIN,
        "title": demo.TITLE,
        "taxonomy": TAXONOMIES[demo.DOMAIN].tree() if demo.DOMAIN in TAXONOMIES else {},
        "cases": cases,
        "live": live,
        "workbench": workbench,
        "model": model if live else None,
        "cloud": cloud if live else None,
        "graph": graph,
        "paths": mined["paths"],
        "eventExamples": getattr(demo, "EVENT_EXAMPLES", ()),
        "version": snapshot.version,
        "counts": Counter(n.kind for n in snapshot.nodes),
        "prompts": PROMPTS[demo.DOMAIN](index) if live else {},
        "reports": results(index, ROOT.parent / "evaluation"),
    }
    template = (ROOT / "presentation.html").read_text(encoding="utf-8")
    for filename in ("completion.js", "graph.js", "presentation.js", "event_view.js"):
        template = template.replace(
            "/* " + filename + " */", (ROOT / filename).read_text(encoding="utf-8")
        )
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return template.replace("<!-- snapshot -->", raw.replace("<", "\\u003c"))


def make_server(index, retriever, html, port, provider=None, options=None):
    page = html.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.send(404, b"{}")
            self.send(200, page, "text/html")

        def do_POST(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
            ):
                return self.send(403, b"{}")
            if self.path not in ("/api/dialogue", "/api/rephrase", "/api/select"):
                return self.send(404, b"{}")
            if self.headers.get_content_type() != "application/json":
                return self.send(415, b"{}")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32768:
                    return self.send(413, b"{}")
                data = json.loads(self.rfile.read(length))
                if (
                    not isinstance(data, dict)
                    or data.get("domain") != index.snapshot.domain
                ):
                    raise ValueError
                messages = data.get("messages")
                result = respond(index, retriever, messages)
                turn = result.pop("current")
                if self.path == "/api/select":
                    # 首轮独立检索实验。只发本句与服务端检索结果，不接受客户端传入的候选。
                    # 后续简答依赖上文，不能把它当成独立问题交给模型。
                    from .cloud import CloudError, CloudModel
                    from .selection import build_messages, parse_selection

                    if not isinstance(provider, CloudModel) or len(messages) != 1:
                        return self.send(409, b"{}")
                    hits = retriever.search(messages[0], limit=3, mode="balanced")
                    candidates = [(hit.node.name, hit.node.description) for hit in hits]
                    pos = None
                    if candidates:
                        try:
                            reply = provider.complete(
                                build_messages(messages[0], candidates)
                            )
                        except CloudError:
                            return self.send(502, b"{}")
                        pos = parse_selection(reply.text, len(candidates))
                    # 模型只能选择候选编号或放弃，不能覆写对话结论和已验证的引用。
                    result = {
                        "titles": [title for title, _ in candidates],
                        "position": pos,
                    }
                elif self.path == "/api/rephrase":
                    if provider is None or not options or turn.status != "out_of_scope":
                        return self.send(409, b"{}")
                    from .rephrase import suggest

                    result = {"proposal": suggest(messages[-1], options, provider)}
                else:
                    result["current"] = asdict(turn)
                body = json.dumps(result, ensure_ascii=True).encode()
            except (ValueError, RecursionError):
                return self.send(400, b"{}")
            self.send(200, body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def launch(demo, args):
    index = Index(build(LOADERS[demo.DOMAIN]()))
    retriever = RETRIEVERS[demo.DOMAIN](index)
    if args.export:
        if args.export.suffix.lower() != ".html":
            raise SystemExit("导出路径应以 .html 结尾")
        html = render(index, retriever, demo)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(html, encoding="utf-8")
        print(args.export)
        return
    provider = options = None
    if args.model:
        from .rephrase import LocalModel

        provider = LocalModel(args.model)
        options = demo.model_options()
    if args.cloud:
        from .cloud import CloudModel

        try:
            provider = CloudModel(args.cloud)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        options = demo.model_options()
    html = render(
        index,
        retriever,
        demo,
        live=True,
        model=provider.model if provider else None,
        cloud=args.cloud,
    )
    with make_server(index, retriever, html, args.port, provider, options) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("GraphMind 开题演示", url, "  按 Ctrl+C 结束", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
