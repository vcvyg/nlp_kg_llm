"""Dialogue policy for contract signing and delivery, independent of ingestion."""

from typing import ClassVar

from graphmind.dialogue import Answer, Hypothesis
from graphmind.knowledge import Node, Source

from .labor_corpus import dataset
from .labor_events import SCHEMA, observe
from .labor_taxonomy import TAXONOMY

__all__ = ["ContractPolicy", "dataset"]

# Freeze only the passages used to approve these replies. A changed edition
# or text must be reviewed before reusing a reply.
PASSAGES = {
    "劳动合同法第十条": "建立劳动关系，应当订立书面劳动合同。 已建立劳动关系，未同时订立书面劳动合同的，应当自用工之日起一个月内订立书面劳动合同。 用人单位与劳动者在用工前订立劳动合同的，劳动关系自用工之日起建立。",
    "劳动合同法第十六条": "劳动合同由用人单位与劳动者协商一致，并经用人单位与劳动者在劳动合同文本上签字或者盖章生效。 劳动合同文本由用人单位和劳动者各执一份。",
}

ANSWERS = {
    "未订立书面合同": (
        "劳动合同法第十条",
        "如果你已经开始上班，公司应在用工之日起一个月内和你签好书面劳动合同。你可以先问问人事，具体哪天能签。",
    ),
    "已签未取得文本": (
        "劳动合同法第十六条",
        "你和公司应该各留一份签好的劳动合同。你可以直接找人事要自己那份，拿到后核对一下双方的签字或盖章。",
    ),
    "合同文本持有": (
        "劳动合同法第十六条",
        "你和公司应该各留一份劳动合同。你已经拿到了自己的那份，保管好就行。",
    ),
}


class ContractPolicy:
    """Record employment events. Only signing and delivery select contract references."""

    taxonomy = TAXONOMY
    domain = "labor_rights"
    predicate = "REFERENCES"
    context_predicates = ("PART_OF",)
    labels: ClassVar = {"signed": "双方是否签过", "received": "是否拿到文本"}
    choices: ClassVar = {
        "signed": ("我没签合同", "签过", "签过，但公司没给我一份", "不清楚"),
        "received": ("我拿到了", "公司没给我一份", "不知道"),
        "done": ("不对，签过，但公司没给我一份", "签过，我拿到了"),
    }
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
            if (
                node.kind == "Article"
                and node.name == article
                and node.description == PASSAGES[article]
                and node.sources
                == (
                    Source(
                        "https://wb.flk.npc.gov.cn/flfg/PDF/7a4f1598675045e49911c6c87225b65d.pdf",
                        "2012-12-28",
                        "《中华人民共和国劳动合同法》"
                        + article.removeprefix("劳动合同法"),
                    ),
                )
                and dict(node.properties).get("document_id") == "contract"
            ):
                excerpt = node.description.split(" ")[1]
                return Answer(reply, (node.id,), ((node.id, excerpt),))
        return None

    @staticmethod
    def check(facts):
        if facts.get("signed") is False and facts.get("received") is True:
            return (
                "你说还没签过，但已经拿到了合同。你拿到的是草稿，还是双方都签过的那份？"
            )
        return ""
