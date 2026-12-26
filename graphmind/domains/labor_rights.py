"""Narrow, hand-authored retrieval fixture. Summaries point to one official document."""

from typing import ClassVar

from graphmind.dialogue import Hypothesis
from graphmind.knowledge import Dataset, Entity, Relation, Source

from .labor_events import SCHEMA, observe

URL = "https://fgk.chinatax.gov.cn/zcfgk/c100009/c5193025/content.html"
VERSION = "2012-12-28"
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


def dataset() -> Dataset:
    def ref(article):
        return Source(URL, VERSION, f"《中华人民共和国劳动合同法》{article}")

    entities = [
        Entity(title, "Article", body, ref(title)) for title, body in ARTICLES.items()
    ]
    relations = []
    for topic, articles in TOPICS.items():
        for title in articles:
            entities.append(Entity(topic, "Issue", "", ref(title)))
            relations.append(Relation(topic, "REFERENCES", title, ref(title)))
    return Dataset(
        "labor_rights",
        "1",
        frozenset({"Article", "Issue"}),
        frozenset({"REFERENCES"}),
        tuple(entities),
        tuple(relations),
    )


class ContractPolicy:
    """Record employment events. Only signing and delivery select contract references."""

    domain = "labor_rights"
    predicate = "REFERENCES"
    questions: ClassVar[dict[str, str]] = {
        "signed": "你和公司双方签过这份书面劳动合同吗？",
        "received": "签完后，你拿到自己那一份合同文本了吗？",
    }
    hypotheses = (
        Hypothesis("未订立书面合同", {"signed": False}),
        Hypothesis("已签未取得文本", {"signed": True, "received": False}),
        Hypothesis("合同文本持有", {"signed": True, "received": True}),
    )
    event_schema = SCHEMA
    parse = staticmethod(observe)

    @staticmethod
    def check(facts):
        if facts.get("signed") is False and facts.get("received") is True:
            return "你说没签过，但收到了文本。请确认是草稿还是双方签过的同一份合同，再一起说明两项情况。"
        return ""
