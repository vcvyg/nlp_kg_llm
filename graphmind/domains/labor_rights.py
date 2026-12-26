"""Narrow, hand-authored retrieval fixture. Summaries point to one official document."""

from typing import ClassVar

from graphmind.dialogue import Answer, Hypothesis
from graphmind.knowledge import Dataset, Entity, Node, Relation, Source

from .labor_events import SCHEMA, observe

URL = "https://fgk.chinatax.gov.cn/zcfgk/c100009/c5193025/content.html"
VERSION = "2012-12-28"
LAW = "劳动合同法"
ARTICLES = {
    "第十条": "劳动关系建立时应订立书面合同。若用工开始时未同时订立，条文规定了自用工之日起一个月内的订立期限。",
    "第十六条": "双方在合同文本上签字或盖章并协商一致后，单位和劳动者应分别持有一份文本。",
    "第八十一条": "未交付合同文本涉及劳动行政部门责令改正。条文另有关于造成损害时赔偿责任的规定。",
}
TOPICS = {
    "未订立书面合同": ("第十条",),
    "已签未取得文本": ("第十六条", "第八十一条"),
    "合同文本持有": ("第十六条",),
}


# A response is tied to the specific summary it relies on. Supporting material
# (e.g. enforcement provisions) is available separately in the review panel.
ANSWERS = {
    "未订立书面合同": (
        "第十条",
        "如果你已经开始上班，公司应在用工之日起一个月内和你签好书面劳动合同。你可以先问问人事，具体哪天能签。",
    ),
    "已签未取得文本": (
        "第十六条",
        "你和公司应该各留一份签好的劳动合同。你可以直接找人事要自己那份，拿到后核对一下双方的签字或盖章。",
    ),
    "合同文本持有": (
        "第十六条",
        "你和公司应该各留一份劳动合同。你已经拿到了自己的那份，保管好就行。",
    ),
}


def dataset() -> Dataset:
    def ref(article):
        return Source(URL, VERSION, f"《中华人民共和国劳动合同法》{article}")

    entities = [
        Entity(title, "Article", body, ref(title)) for title, body in ARTICLES.items()
    ]
    entities.append(
        Entity(LAW, "Law", "《中华人民共和国劳动合同法》2012 年修正文本", ref(""))
    )
    relations = [Relation(title, "PART_OF", LAW, ref(title)) for title in ARTICLES]
    for topic, articles in TOPICS.items():
        for title in articles:
            entities.append(Entity(topic, "Issue", "", ref(title)))
            relations.append(Relation(topic, "REFERENCES", title, ref(title)))
    return Dataset(
        "labor_rights",
        "2",
        frozenset({"Article", "Issue", "Law"}),
        frozenset({"REFERENCES", "PART_OF"}),
        tuple(entities),
        tuple(relations),
    )


class ContractPolicy:
    """Record employment events. Only signing and delivery select contract references."""

    domain = "labor_rights"
    predicate = "REFERENCES"
    context_predicates = ("PART_OF",)
    questions: ClassVar[dict[str, str]] = {
        "signed": "你和公司都在这份劳动合同上签过字或盖过章吗？",
        "received": "签完以后，你拿到自己那份合同了吗？",
    }
    hypotheses = (
        Hypothesis("未订立书面合同", {"signed": False}),
        Hypothesis("已签未取得文本", {"signed": True, "received": False}),
        Hypothesis("合同文本持有", {"signed": True, "received": True}),
    )
    event_schema = SCHEMA
    parse = staticmethod(observe)

    @staticmethod
    def answer(topic: str, evidence: tuple[Node, ...]) -> Answer | None:
        article, reply = ANSWERS[topic]
        for node in evidence:
            if node.name == article and node.description == ARTICLES[article]:
                return Answer(reply, (node.id,))
        return None

    @staticmethod
    def check(facts):
        if facts.get("signed") is False and facts.get("received") is True:
            return (
                "你说还没签过，但已经拿到了合同。你拿到的是草稿，还是双方都签过的那份？"
            )
        return ""
