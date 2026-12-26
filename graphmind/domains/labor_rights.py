"""Narrow, hand-authored retrieval fixture. Summaries point to one official document."""

import re
from typing import ClassVar

from graphmind.dialogue import Hypothesis, Observation
from graphmind.knowledge import Dataset, Entity, Relation, Source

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
    """Only accept explicit statements about signing or receiving one written contract."""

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
    unsupported = (
        "这里只演示一份劳动合同的签订和文本交付。请用简短陈述补充，换一份合同请重开。"
    )

    # Full clauses, not substring matching. In particular “没签过” must never
    # trigger “签过”, and “不知道签没签” is not a denial.
    _contract = r"(?:这份|一份)?(?:书面)?(?:劳动)?合同(?:文本|副本)?"
    _rules = (
        (
            "signed",
            None,
            r"(?:不确定|不记得|不知道|不清楚)(?:自己)?(?:是否|有没有)?签(?:没签|过|了)?",
        ),
        (
            "signed",
            False,
            r"(?:还|一直|从来|根本)?(?:没|没有|未)签(?:过|订过|订|字|署)?",
        ),
        ("signed", True, r"(?:已经|确实|其实)?签(?:过|了|好了|过了|字了|订了|署了)"),
        (
            "received",
            None,
            r"(?:不确定|不记得|不知道|不清楚)(?:是否|有没有)?(?:收到|拿到)",
        ),
        (
            "received",
            False,
            r"(?:还|一直|从来)?(?:没|没有|未)(?:拿到|收到|领到|给我|发给我|交给我)(?:一份)?",
        ),
        (
            "received",
            True,
            r"(?:已经)?(?:拿到|收到|领到|给了我|交给我)(?:了)?(?:一份)?",
        ),
    )

    @staticmethod
    def check(facts):
        if facts.get("signed") is False and facts.get("received") is True:
            return "你说没签过，但收到了文本。请确认是草稿还是双方签过的同一份合同，再一起说明两项情况。"
        return ""

    def parse(self, text, pending, started):
        text = re.sub(r"[\s。！!]+", "", text)
        if not text or re.search(
            r"上一家|之前的公司|另一|别的|上份|上一份|如果|假如|[？?]", text
        ):
            return Observation({}, stop=self.unsupported)
        if pending:
            if text in {"是", "是的", "有", "对", "嗯"}:
                return Observation({pending: True})
            if text in {"否", "没有", "没", "不是"}:
                return Observation({pending: False})
            if text in {"不知道", "不确定", "不清楚", "不记得了", "忘了", "记不清了"}:
                return Observation({pending: None})
        facts = {}
        for clause in re.split(r"[,，;；]|但是|但|不过|而且|然后|可是", text):
            if not clause or clause in {
                "不对",
                "我说错了",
                "说错了",
                "更正一下",
                "其实",
            }:
                continue
            # Who did what matters. An employer receiving a copy or signing
            # alone is not evidence of delivery to me or a completed signing.
            employer = re.match(r"^(?:公司|单位|老板|用人单位)", clause)
            if employer:
                clause = clause[employer.end() :]
                if not re.search(r"(?:给了?我)", clause):
                    return Observation({}, stop=self.unsupported)
            else:
                if clause.startswith("我") and "给" in clause:
                    return Observation({}, stop=self.unsupported)
                clause = re.sub(r"^(?:我和公司|我们双方|双方|我们|我)", "", clause)
            if re.fullmatch(
                r"(?:手上|手里)?(?:没有|没|找不到)" + self._contract, clause
            ):
                # Not having it on hand says nothing about signing or delivery.
                if started:
                    return Observation({}, stop="请说明签过没有、是否曾经拿到过文本。")
                continue
            if not started and "合同" not in text:
                return Observation({}, stop=self.unsupported)
            clause = re.sub(
                "^" + self._contract + "|" + self._contract + "$", "", clause
            )
            for field, value, pattern in self._rules:
                if re.fullmatch(pattern, clause):
                    if field in facts and facts[field] != value:
                        return Observation(
                            {}, conflict="同一条消息里有两种说法，请确认后再说一次。"
                        )
                    facts[field] = value
                    break
            else:
                return Observation({}, stop=self.unsupported)
        if not facts and (started or "合同" not in text):
            return Observation({}, stop=self.unsupported)
        return Observation(facts)
