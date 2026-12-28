"""Annual baseline only. Never infer cumulative service from a single job."""

import re
from typing import ClassVar

from graphmind.dialogue import Answer, Hypothesis, Observation
from graphmind.events import (
    EventSchema,
    EventType,
    Extraction,
    Frame,
    Participant,
    Span,
    When,
)
from graphmind.knowledge import Source, digest

from .labor_taxonomy import TAXONOMY

_TOPIC = "带薪年休假"
_BANDS = {
    "under10": ("满 1 年不满 10 年", 5),
    "under20": ("满 10 年不满 20 年", 10),
    "over20": ("满 20 年", 15),
}
# Pin the reviewed text as well as the article number. A changed edition
# must be reviewed before reusing the template.
_REVIEWED = {
    "第二条": "9441c9161518cb0678603e5151d28686bc3f1d5d4d8222fa47ed17f7b3b50e8f",
    "第三条": "a8de66978a3f78848d948ab4435b67e5fe03340ff42a28af11d0face68ab1363",
    "第四条": "1952721ec529fcedc8b7da81f544724570b0029ebe3420b8ac36137cabf7ae35",
}
_ROLE = frozenset({"职工"})
_CONTINUOUS = "连续工作满一年"
_SERVICE = "累计工作年限"
_DURATION = re.compile(
    r"(?P<kind>连续(?:工作|上班)?|累计(?:工作|工龄|上班)?|总工龄|一共工作|工龄)?"
    r"(?:已经|已)?(?:有了|了|有|是|满|工作了|工作满)?"
    r"(?P<period>(?P<number>[0-9]{1,3}|[一二两三四五六七八九十]{1,3})(?P<unit>年|个月))了?"
)
_LEAVE = re.compile(r"(?:带薪)?年休?假")
_QUESTION = re.compile(
    r"(?:请问)?(?:我|今年|每年|全年|一年|正常|一般|通常|的|能|可|可以|有|休|享受|享有|享|应|该|算|是|多少|几|天|吗|多久|多长|时间|怎么|呢|啊|能不能|想问一下)*"
)
_UNKNOWN = {"不确定", "不知道", "不清楚", "记不清了"}
_LIMIT = (
    "我能帮你核对全年年假的基准天数。请先说说连续工作是否满一年，以及累计工作了多久。"
)


def _count(raw):
    if raw.isdigit():
        return int(raw)
    numbers = "零一二三四五六七八九"
    raw = raw.replace("两", "二")
    if len(raw) == 1 and raw in numbers:
        return numbers.index(raw)
    if re.fullmatch(r"[一二三四五六七八九]?十[一二三四五六七八九]?", raw):
        a, b = raw.split("十")
        return 10 * (numbers.index(a) if a else 1) + (numbers.index(b) if b else 0)
    return None


def _detail(span, pending):
    body = re.sub(
        r"^(?:不对|更正一下|其实|我说错了)?(?:我的|我)?", "", span.text.strip()
    )
    body = re.sub(r"^算上(?:之前|以前)(?:几家|的)?(?:单位|公司)我?", "", body)
    who = (Participant("职工", "本人", "我"),) if "我" in span.text else ()
    if body in _UNKNOWN and pending:
        return Frame(
            _CONTINUOUS if pending == "continuous" else _SERVICE,
            span,
            who,
            polarity="unknown",
        )
    if pending == "continuous" and body in {
        "是",
        "是的",
        "有",
        "满了",
        "已经满了",
        "满一年了",
    }:
        return Frame(_CONTINUOUS, span, who)
    if (
        pending == "continuous"
        and body in {"否", "没有", "还没", "没满", "没满一年", "还没满一年"}
    ) or re.fullmatch(
        r"连续(?:工作|上班)?(?:时间)?(?:还)?(?:未|没|没有|不)满(?:一年|1年|12个月)",
        body,
    ):
        return Frame(_CONTINUOUS, span, who, polarity="denied")
    m = _DURATION.fullmatch(body)
    if not m:
        return None
    kind = m["kind"] or ""
    count = _count(m["number"])
    if count is None:
        return None
    months = count * (12 if m["unit"] == "年" else 1)
    if months > 80 * 12:
        return None
    when = When(duration=m["period"])
    if not kind and not pending and "工作" in body:
        return Frame("工作时长", span, who, when)
    if kind.startswith("连续") or (not kind and pending == "continuous"):
        return Frame(
            _CONTINUOUS,
            span,
            who,
            when,
            polarity="affirmed" if months >= 12 else "denied",
        )
    if (not kind and pending != "tenure") or months < 12:
        return None
    return Frame(
        _SERVICE,
        span,
        who,
        when,
        value="under10" if months < 120 else "under20" if months < 240 else "over20",
    )


class LeavePolicy:
    taxonomy = TAXONOMY
    domain = "labor_rights"
    predicate = "REFERENCES"
    context_predicates = ("PART_OF",)
    event_schema = EventSchema(
        domain,
        {
            "工作时长": EventType(_ROLE),
            _CONTINUOUS: EventType(_ROLE, "continuous"),
            _SERVICE: EventType(_ROLE, "tenure", frozenset(_BANDS)),
        },
    )
    questions: ClassVar[dict[str, str]] = {
        "continuous": "你已经连续工作满一年了吗？",
        "tenure": "把以前的工作时间也算上，你累计工作了多少年？",
    }
    labels: ClassVar[dict[str, str]] = {"continuous": _CONTINUOUS, "tenure": _SERVICE}
    values: ClassVar[dict[str, str]] = {key: band for key, (band, _) in _BANDS.items()}
    choices: ClassVar[dict[str, tuple[str, ...]]] = {
        "continuous": ("连续工作满一年了", "连续工作还没满一年", "不确定"),
        "tenure": ("累计工作3年", "累计工作10年", "累计工作20年", "不清楚"),
    }
    hypotheses = (
        Hypothesis(_TOPIC, {"continuous": False}),
        *(Hypothesis(_TOPIC, {"continuous": True, "tenure": k}) for k in _BANDS),
    )

    @staticmethod
    def matches(text):
        return bool(_LEAVE.search(text))

    @staticmethod
    def parse(text, pending, started):
        frames = []
        is_question = False
        for match in re.finditer(r"[^，,。！!；;？?\n]+", text):
            clause = match[0].strip()
            if not clause or clause in {"不对", "更正一下", "我说错了", "其实", "请问"}:
                continue
            source = Span(match.start(), match.end(), match[0])
            inline = False
            if _LEAVE.search(clause):
                if _QUESTION.fullmatch(_LEAVE.sub("", clause)):
                    is_question = True
                    continue
                # Separate an explicit duration from the request without
                # including the question in the provenance of the assertion.
                duration = re.match(r".{0,32}?(?:个?月|年)了?", match[0])
                if duration:
                    tail = match[0][duration.end() :].strip()
                    if _LEAVE.search(tail) and _QUESTION.fullmatch(
                        _LEAVE.sub("", tail)
                    ):
                        source = Span(
                            match.start(), match.start() + duration.end(), duration[0]
                        )
                        is_question = inline = True
            frame = _detail(source, pending)
            if frame is None or (
                not inline and text[match.end() :].startswith(("？", "?"))
            ):
                return Observation({}, stop=_LIMIT)
            if any(
                f.what == frame.what and f.when.duration != frame.when.duration
                for f in frames
            ):
                return Observation(
                    {}, conflict="你提到了两个不同的工作时长，请核对后再说一次。"
                )
            frames.append(frame)
        if not is_question and (
            not frames or any(f.what == "工作时长" for f in frames)
        ):
            return Observation({}, stop=_LIMIT)
        return Observation(
            {}, extraction=Extraction(tuple(frames)), intent="全年年休假基准天数"
        )

    @staticmethod
    def check(facts):
        return ""

    @staticmethod
    def validate_situation(situation):
        months = {}
        for event in situation.events:
            if event.when.duration and event.polarity == "affirmed":
                period = _DURATION.fullmatch(event.when.duration)
                if period:
                    months[event.what] = _count(period["number"]) * (
                        12 if period["unit"] == "年" else 1
                    )
        if months.get(_CONTINUOUS, 0) > months.get(_SERVICE, float("inf")):
            return "连续工作的时间比累计工龄还长，能再核对一下这两个时间吗？"
        return ""

    @staticmethod
    def reply(topic, evidence, facts):
        if topic != _TOPIC:
            return None
        verified = {}
        for node in evidence:
            props = dict(node.properties)
            label = props.get("label")
            if (
                node.kind == "Article"
                and props.get("document_id") == "leave"
                and node.name == "职工带薪年休假条例" + str(label)
                and node.sources
                == (
                    Source(
                        "https://wb.flk.npc.gov.cn/xzfg/PDF/90efc2620db049928d71a7de098554bc.pdf",
                        "2007-12-14",
                        f"《职工带薪年休假条例》{label}",
                    ),
                )
                and digest(node.description) == _REVIEWED.get(label)
            ):
                verified[label] = node.id
        if facts.get("continuous") is False:
            needed = ("第二条",)
            focus = "连续工作1年以上的，享受带薪年休假"
            message = "按你说的情况，连续工作还没满一年，暂时不满足这项带薪年休假的连续工作条件。"
        elif facts.get("continuous") is True and facts.get("tenure") in _BANDS:
            band, days = _BANDS[facts["tenure"]]
            needed = ("第三条", "第二条", "第四条")
            focus = {
                "under10": "职工累计工作已满1年不满10年的，年休假5天",
                "under20": "已满10年不满20年的，年休假10天",
                "over20": "已满20年的，年休假15天",
            }[facts["tenure"]]
            message = (
                f"按你说的累计工龄（{band}），全年带薪年休假的基准是 {days} 天。"
                "法定休假日和休息日不算在内。病假、事假或寒暑假等情况可能影响当年能否享受年假。"
            )
        else:
            return None
        if not set(needed) <= verified.keys():
            return None
        return Answer(
            message, tuple(verified[k] for k in needed), ((verified[needed[0]], focus),)
        )
