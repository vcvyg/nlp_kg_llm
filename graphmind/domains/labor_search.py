"""Labor terminology and identifier rules for offline candidate search."""

import json
import re

from graphmind.query import Index
from graphmind.retrieval import Retriever, SearchQuery

from .labor_corpus import ROOT

# Colloquial wording only links to existing topics. An edge in the supplied
# snapshot is still required for each document returned by the graph route.
_CUES = (
    (
        r"每日工作|每周工作|工作时间.{0,4}(?:时长|规定|上限)|每天.{0,4}(?:工作|上班).{0,3}小时",
        "工作时间与休息",
    ),
    (r"加班.{0,8}(?:证据|证明|举证)", "劳动争议举证"),
    (r"加班.{0,6}(?:时长|最多|上限|限制|多长|多久)|延长工作时间", "延长工时限制"),
    (r"加班|补休|调休|休息日上班|休息日工作", "加班工资"),
    (r"年休假|带薪休假|年假", "带薪年休假"),
    (
        r"(?:上下班|[上下]班|通勤).{0,8}(?:交通事故|车祸|受伤|被撞|工伤|摔伤)",
        "通勤工伤",
    ),
    (
        r"工伤.{0,8}(?:申报|申请|材料|多久|期限|时限)|(?:申请|申报).{0,3}工伤",
        "申请工伤认定",
    ),
    (r"停工留薪|工伤.{0,6}工资", "工伤停工留薪"),
    (r"仲裁.{0,8}(?:时效|过期|失效)|多久.{0,6}(?:申请)?仲裁", "仲裁期限"),
    (r"哪里.{0,6}仲裁|仲裁.{0,4}(?:地点|管辖)", "仲裁管辖"),
    (r"试用期.{0,6}(?:薪|工资)", "试用期工资"),
    (r"试用期.{0,6}(?:辞退|解雇|解除)", "试用期解除"),
    (r"试用期.{0,6}(?:多久|多长|最长|个月)", "试用期约定"),
    (r"二倍工资|双倍工资", "未签合同二倍工资"),
    (r"(?:没|未|不).{0,3}签(?:过|订|订过)?(?:书面)?(?:劳动)?合同", "未订立书面合同"),
    (
        r"(?:劳动合同|签.{0,4}合同).{0,8}(?:不给|没给|未给|没拿到|没收到)|(?:没给|没拿到).{0,4}劳动合同",
        "已签未取得文本",
    ),
    (r"辞职.{0,5}(?:提前|通知)|提前.{0,6}辞职", "主动辞职"),
    (r"竞业(?:限制|禁止|协议)", "竞业限制协议"),
    (r"(?:怀孕|孕期|孕妇).{0,8}(?:辞退|解除|降薪)|孕期保护", "孕期保护"),
    (
        r"(?:拖欠|[没不][给发]|克扣).{0,4}工资|工资.{0,8}(?:拖欠|没发|不发)|欠薪",
        "工资拖欠",
    ),
    (r"公积金.{0,6}(?:提取|取出)|提取.{0,4}公积金", "公积金提取"),
    (r"公积金.{0,8}(?:缴|交)|(?:交|缴存).{0,4}公积金", "公积金缴存"),
    (r"失业.{0,4}(?:保险金|救济金|补助金)|失业金", "失业保险待遇"),
    (
        r"社保.{0,8}(?:欠|没交|补缴|不交)|(?:漏缴|拒缴|没交|不买|停缴).{0,3}社保",
        "社会保险欠缴",
    ),
)
_NUMBER = re.compile(r"第?([一二三四五六七八九十百零〇\d]+)条")
_WIDTH = str.maketrans("０１２３４５６７８９()", "0123456789（）")
_SUBJECT = re.compile(
    "劳动|劳务|薪|工资|社保|医保|保险金|参保|公积金|工伤|伤残|工亡|病假|年假|年休假|休假|补休|调休|"
    "职工|工会|工时|休息日|工作时间|职业病|安全生产|就业|失业|招聘|试用期|辞职|辞退|离职|"
    "入职|解雇|裁员|仲裁|竞业|怀孕|孕期|生育|产假|哺乳|最低工资|加班|经济补偿|用人单位"
)


def make_retriever(index: Index) -> Retriever:
    if index.snapshot.domain != "labor_rights":
        raise ValueError("labor search requires the labor_rights snapshot")
    topics = json.loads((ROOT / "topics.json").read_text(encoding="utf-8"))
    # Preserve the curated reading order as a tie-breaker, never as a source of edges.
    priorities = {
        (topic, key): i
        for topic, row in topics.items()
        for i, key in enumerate(row["references"])
    }

    def priority(topic, node):
        fields = dict(node.properties)
        identifier = f"{fields.get('document_id')}:{fields.get('number')}"
        return priorities.get((topic, identifier), len(priorities))

    terms = set()
    topic_terms = set()
    titles = set()
    aliases = {}
    for node in index.snapshot.nodes:
        if node.kind in {"Issue", "Actor", "Concept"}:
            terms.update((node.name, *node.aliases))
        if node.kind == "Issue":
            topic_terms.update((node.name, *node.aliases))
        if node.kind == "Law":
            titles.update((node.name, *node.aliases))
            terms.update((node.name, *node.aliases))
        if node.kind in {"Article", "Annex"}:
            for name in (node.name, *node.aliases):
                aliases.setdefault(name, []).append(node)

    def prepare(text: str):
        compact = re.sub(r"\s+", "", text.translate(_WIDTH))
        references = []
        for match in _NUMBER.finditer(compact):
            # Require a file name immediately before every explicit number.
            prefix = compact[: match.start()]
            title = max(
                (t for t in titles if prefix.endswith((t, f"《{t}》"))),
                key=len,
                default="",
            )
            nodes = aliases.get(f"{title}第{match[1]}条", ())
            if len(nodes) != 1:
                return None
            node = nodes[0]
            if "excluded" in dict(node.properties) and re.match(
                r"第[一1]款", compact[match.end() :]
            ):
                return None
            references.append(node.name)
        if references:
            names = tuple(dict.fromkeys(references))
            return SearchQuery(" ".join(names), targets=names)
        if compact in topic_terms:
            return SearchQuery(compact)
        if re.search("租房|房屋租赁|买卖合同|商事仲裁|国际仲裁", compact):
            return None
        hints = tuple(topic for pattern, topic in _CUES if re.search(pattern, compact))
        if (
            not hints
            and not _SUBJECT.search(compact)
            and not any(t in compact for t in terms)
        ):
            return None
        return SearchQuery(compact, topics=hints)

    return Retriever(
        index,
        topic_kind="Issue",
        predicate="REFERENCES",
        target_kinds=frozenset({"Article", "Annex"}),
        prepare=prepare,
        priority=priority,
    )
