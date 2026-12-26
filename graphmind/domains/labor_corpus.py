"""Parse pinned NPC database Markdown. All legal vocabulary and overrides stay here."""

import json
import re
from datetime import date
from pathlib import Path

from graphmind.knowledge import Dataset, Entity, Relation, Source, clean
from graphmind.pipeline import Document, Segment, ingest

ROOT = Path(__file__).resolve().parents[2] / "data" / "labor_rights"
NUMBER = r"[一二三四五六七八九十百零〇]+"
ARTICLE = re.compile(rf"^(第({NUMBER})条)\s*(.*)$")
HEADING = re.compile(rf"^第{NUMBER}([章节])\s*.+")
# Only literal mentions are indexed. A mention makes no assertion of applicability.
TERMS = {
    "Actor": "用人单位 劳动者 派遣单位 用工单位 女职工 农民工 未成年工 工伤职工 劳动争议仲裁委员会 社会保险经办机构 劳动行政部门 人民法院 职业中介机构",
    "Concept": "书面劳动合同 无固定期限劳动合同 集体合同 劳动报酬 延长工作时间 经济补偿金 赔偿金 二倍工资 试用期 竞业限制 劳务派遣 非全日制用工 工伤保险待遇 劳动能力鉴定 停工留薪期 生育津贴 失业保险金 最低工资标准 举证责任 职业病危害 社会保险费 劳动保障监察",
}


def number(value: str) -> int:
    for unit, multiplier in (("百", 100), ("十", 10)):
        if unit in value:
            left, right = value.split(unit, 1)
            return (number(left) if left else 1) * multiplier + number(right)
    return int(
        "".join(str("零一二三四五六七八九".index(c)) for c in value.replace("〇", "零"))
        or 0
    )


def split(doc: Document):
    _, header, body = doc.text.split("---", 2)
    meta = {
        k: json.loads(v)
        for k, v in (line.split(": ", 1) for line in header.strip().splitlines())
    }
    title, short = meta["title"], doc.entry["short"]
    published, effective = meta["publish"][:10], meta["effective_date"][:10]
    cutoff = date.fromisoformat(doc.as_of)
    if (
        title != doc.entry["title"]
        or meta["status"] != "有效"
        or date.fromisoformat(published) > cutoff
        or (effective and date.fromisoformat(effective) > cutoff)
    ):
        raise ValueError(f"unexpected title, date or status: {doc.id}")
    url = meta["download_link_pdf"] or meta["url"]
    if not url.startswith(("https://flk.npc.gov.cn/", "https://wb.flk.npc.gov.cn/")):
        raise ValueError(f"unexpected source: {doc.id}")

    def source(locator=""):
        return Source(url, published, f"《{title}》{locator}")

    yield Segment(
        doc.id,
        title,
        source(),
        {
            "short": short,
            "document_id": doc.id,
            "office": meta["office"],
            "category": meta["type"],
            "published": published,
            "effective": effective,
            "database_url": meta["url"],
            "sha256": doc.entry["sha256"],
        },
    )
    # The mirror sometimes carries a TOC. Only the last heading before article 1
    # belongs to the body. Flush the previous text before switching headings.
    chapter = section = ""
    rows = []
    current = None
    for raw in body.splitlines():
        line = raw.strip().lstrip("#").strip()
        if not line or line in ("PAGE", "1"):
            continue
        if match := HEADING.fullmatch(line):
            if match[1] == "章":
                chapter, section = clean(line), ""
            else:
                section = clean(line)
            current = None
        elif match := ARTICLE.fullmatch(line):
            label, value, content = match.groups()
            seq = number(value)
            if seq != len(rows) + 1:
                raise ValueError(f"article sequence error: {doc.id} {label}")
            current = [content] if content else []
            rows.append((str(seq), label, chapter, section, current))
        elif line == "附录：":
            current = []
            rows.append(("annex", "附录", "", "", current))
        elif current is not None:
            current.append(line)
    if sum(row[0].isdigit() for row in rows) != doc.entry["expected_articles"]:
        raise ValueError(f"article count mismatch: {doc.id}")
    for seq, label, chapter, section, parts in rows:
        key = f"{doc.id}:{seq}"
        fields = {
            "document_id": doc.id,
            "number": seq,
            "label": label,
            "chapter": chapter,
            "section": section,
        }
        if key == "spc1:32":
            # SPC interpretation II, article 21. Keep the original in raw/ only.
            if (
                len(parts) != 2
                or not parts[0].endswith("按劳务关系处理。")
                or not parts[1].startswith("企业停薪留职人员")
            ):
                raise ValueError("review spc1:32 before indexing")
            parts = parts[1:]
            fields["excluded"] = (
                "第一款自2025-09-01废止，见劳动争议解释（二）第二十一条"
            )
            locator = label + "第二款"
        else:
            locator = label
        yield Segment(key, "\n".join(parts), source(locator), fields)


def extract(segments: dict[str, Segment]) -> Dataset:
    entities, edges = [], []
    docs = {k: s for k, s in segments.items() if "short" in s.fields}
    laws = {k: s.fields["short"] for k, s in docs.items()}
    names = {}
    titles = {}
    for key, s in docs.items():
        titles[s.text] = titles[laws[key]] = key
        entities.append(
            Entity(
                laws[key], "Law", s.text, s.source, (s.text,), tuple(s.fields.items())
            )
        )
    for key, s in segments.items():
        if key in docs:
            continue
        f = s.fields
        doc, label, seq = f["document_id"], f["label"], f["number"]
        law, title = laws[doc], docs[doc].text
        name = names[key] = law + label
        kind = "Article" if seq.isdigit() else "Annex"
        aliases = (title + label, f"《{title}》{label}", f"《{law}》{label}")
        if kind == "Article":
            aliases += tuple(
                f"{prefix}第{seq}条"
                for prefix in (law, title, f"《{law}》", f"《{title}》")
            )
        entities.append(Entity(name, kind, s.text, s.source, aliases, tuple(f.items())))
        edges.append(Relation(name, "PART_OF", law, s.source))
        if chapter := f["chapter"]:
            chapter_name = law + "·" + chapter
            ref = Source(
                s.source.document, s.source.version, docs[doc].source.locator + chapter
            )
            entities.append(Entity(chapter_name, "Chapter", chapter, ref))
            edges.append(Relation(chapter_name, "PART_OF", law, ref))
            edges.append(Relation(name, "IN_CHAPTER", chapter_name, s.source))
        for kind, words in TERMS.items():
            for term in words.split():
                if term in s.text:
                    entities.append(Entity(term, kind, "", s.source))
                    edges.append(Relation(name, "MENTIONS", term, s.source))

    # Match only explicit article references, including a directly enumerated
    # list. Do not infer targets for "前条", unqualified numbers or annexes.
    prefixes = "|".join(map(re.escape, sorted(titles, key=len, reverse=True)))
    citation = re.compile(
        rf"(本法|本条例|本办法|本规定|本解释|《(?:{prefixes})》|{prefixes})(第{NUMBER}条(?:、第{NUMBER}条)*)"
    )
    for key, name in names.items():
        s = segments[key]
        for match in citation.finditer(s.text):
            prefix = match[1].strip("《》")
            target = titles.get(prefix, s.fields["document_id"])
            if prefix.startswith("本") and not docs[target].text.endswith(prefix[1:]):
                continue
            for num in re.findall(NUMBER, match[2]):
                ref_key = f"{target}:{number(num)}"
                if ref_key != key and ref_key in names:
                    edges.append(Relation(name, "CITES", names[ref_key], s.source))
    if "第三十二条第一款同时废止" not in segments["spc2:21"].text:
        raise ValueError("missing repeal notice")
    edges.append(
        Relation(
            names["spc2:21"],
            "REPEALS_PARA_1",
            names["spc1:32"],
            segments["spc2:21"].source,
        )
    )
    topics = json.loads((ROOT / "topics.json").read_text(encoding="utf-8"))
    for topic, record in topics.items():
        for key in record["references"]:
            ref = segments[key].source
            entities.append(Entity(topic, "Issue", "", ref, tuple(record["aliases"])))
            edges.append(Relation(topic, "REFERENCES", names[key], ref))
    return Dataset(
        "labor_rights",
        "3",
        frozenset({"Law", "Chapter", "Article", "Annex", "Issue", "Actor", "Concept"}),
        frozenset(
            {
                "REFERENCES",
                "PART_OF",
                "IN_CHAPTER",
                "MENTIONS",
                "CITES",
                "REPEALS_PARA_1",
            }
        ),
        tuple(entities),
        tuple(edges),
    )


def dataset() -> Dataset:
    return ingest(ROOT, "labor_rights", split, extract)
