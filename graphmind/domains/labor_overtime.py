"""One overtime episode. Distinguish an assigned day type from a calendar date."""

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
from graphmind.knowledge import Node, Source, digest

from .labor_taxonomy import TAXONOMY

_TOPIC = "加班工资"
_DAY = "day_type"
_REST = "compensatory"
_DAYS = {
    "工作日": "workday",
    "平日": "workday",
    "正常上班日": "workday",
    "休息日": "rest_day",
    "周休日": "rest_day",
    "公休日": "rest_day",
    "法定休假日": "holiday",
    "法定节假日": "holiday",
    "法定节日": "holiday",
    "法定假日": "holiday",
}
_DAY_RE = re.compile("|".join(_DAYS))
_OVERTIME = re.compile("加班|延长工作时间|延时工作")
_DATE = re.compile(
    r"(?:上|本|这|下)?(?:周|星期)[一二三四五六日天末]|昨天|前天|今天|\d{1,2}月\d{1,2}[日号]"
)
_UNSURE = re.compile("不知道|不清楚|不确定|说不准|记不清|忘了")
_SOURCE = Source(
    "https://wb.flk.npc.gov.cn/flfg/PDF/19c9edd3922e4e34af9cddb3c492e398.pdf",
    "2018-12-29",
    "《中华人民共和国劳动法》第四十四条",
)
# Digest of the reviewed, normalized article. Changes require a new review.
_BODY = "622badcba213bcd5879d2e473083f1edaeb551331215990354d507894d724e58"
_ROLES = frozenset({"员工", "安排方"})
_SCHEMA = EventSchema(
    "labor_rights",
    {
        "加班": EventType(_ROLES),
        "加班日期性质": EventType(frozenset(), _DAY, values=frozenset(_DAYS.values())),
        "补休安排": EventType(frozenset(), _REST),
    },
)

# Only an explicit inability to offer leave supports the second rate. A missed
# or pending break, or a promise with no arrangements, is not that statement.
_CANNOT = re.compile(
    r"(?:不能够?|不可以|无法|没法|安排不了|不允许|不给)(?:给我安排|安排|给我|让)?我?(?:补休|调休)"
    r"|(?:补休|调休)不了"
)
_ARRANGED = re.compile(
    r"(?:(?:已(?:经)?|给我|给了我)安排|安排(?:了|好|好了|过))我?(?:补休|调休)"
    r"|(?:已(?:经)?|安排)(?:补休|调休)了?|(?:补休|调休)(?:过|了|已安排)"
)
_PENDING = re.compile(
    r"(?:没(?:有)?|还没|尚未|暂时|还未|未|不|可以|能|会|计划|答应|准备|将)(?:给我)?"
    r"(?:安排(?:过|好)?)?(?:补休|调休)|(?:补休|调休)(?:还没|没|未)"
)
_OTHER_HOURS = re.compile(
    "不定时|综合(?:计算|计时|工时)|非标准工时|特殊工时|非全日制|小时工"
)
_UNSUPPORTED = "可以只说一次实际加班的情况吗？请说明那天的排班，以及公司是怎么安排的。"


def _activity(source: Span) -> Frame | None:
    """Extract only explicitly stated details from the overtime clause."""
    text = source.text
    action = re.search(r"加班(?!费|工资|报酬|补贴)|延长工作时间|延时工作", text)
    if not action:
        return None
    prefix = text[: action.start()]
    employer = re.search(
        r"(用人单位|公司|单位|老板|主管|经理).{0,12}?(?:要求|安排|让|通知)", prefix
    )
    # A general question like “工作日加班怎么算” does not assert attendance.
    if (
        not employer
        and "我" not in prefix
        and not re.match(r"了|[一二三四五六七八九十两半\d]", text[action.end() :])
    ):
        return None
    who = []
    if employer:
        who.append(Participant("安排方", employer[1], employer[1]))
    if "我" in prefix:
        who.append(Participant("员工", "我", "我"))
    occurred = _DATE.search(prefix)
    duration = re.match(
        r"了?([零一二三四五六七八九十两半\d.]+个?(?:小时|钟头|分钟))",
        text[action.end() :],
    )
    place = re.search(r"在([\u4e00-\u9fff]{2,6}?)(?=通过|用|因|上周|周|$)", prefix)
    if place and (_DAY_RE.search(place[1]) or _DATE.search(place[1])):
        place = None
    how = re.search(r"(?:通过|用)?(?:微信|邮件|短信|电话|钉钉|口头)", prefix)
    reason = re.search(
        r"(?:因为|由于|因)(.{1,12}?)(?=周|上周|在|通过|公司|老板|要求|让|$)", prefix
    )
    return Frame(
        "加班",
        source,
        tuple(who),
        when=When(
            occurred=occurred[0] if occurred else None,
            duration=duration[1] if duration else None,
        ),
        where=place[1] if place else None,
        why=reason[1] if reason else None,
        how=how[0] if how else None,
    )


def _frames(source: Span, pending: str | None, started: bool):
    part = source.text.strip()
    if _UNSURE.search(part):
        if "补休" in part or "调休" in part or pending == _REST:
            yield Frame("补休安排", source, polarity="unknown")
        elif _DAY_RE.search(part) or pending == _DAY:
            yield Frame("加班日期性质", source, polarity="unknown")
        return
    if not re.search("不是(?:在)?.{0,6}加班", part) and (activity := _activity(source)):
        yield activity
    # A question about a possible classification is not a factual answer.
    for match in _DAY_RE.finditer(part):
        before, after = part[: match.start()], part[match.end() :]
        # "安排工作日补休" dates the replacement leave, not the overtime.
        if re.match(r"(?:再|进行|安排)?(?:调休|补休)", after) or re.search(
            r"(?:调休|补休)(?:安排|定)?在$", before
        ):
            continue
        if before.endswith(("不是", "不是在", "非", "不算", "是否", "是不是")):
            continue
        if re.search(r"还是|或者|算不算|是不是|(?:工作日|假日|休息日)吗", part):
            continue
        yield Frame("加班日期性质", source, value=_DAYS[match[0]], content=match[0])
    if re.search("能不能|可不可以|是否|能否|吗|有没有|如何", part):
        return
    if re.search(
        r"(?:我(?:自己)?|暂时)(?:无法|不能|没法)(?:调休|补休)|不是不能|并非不能|取消|撤回|反悔",
        part,
    ):
        if started and pending != _DAY:
            yield Frame("补休安排", source, polarity="unknown")
        return
    if _CANNOT.search(part) or (
        pending == _REST and part in {"不能", "没法", "不行", "无法安排", "安排不了"}
    ):
        yield Frame("补休安排", source, polarity="denied")
    elif _PENDING.search(part):
        # Preserve the initial clarification opportunity. On a correction clear
        # any previous definite value without converting uncertainty to 'no'.
        if started and pending != _DAY:
            yield Frame("补休安排", source, polarity="unknown")
    elif _ARRANGED.search(part) or (
        pending == _REST and part in {"安排了", "已经安排了", "休了"}
    ):
        yield Frame("补休安排", source)


class OvertimePolicy:
    taxonomy = TAXONOMY
    domain = "labor_rights"
    predicate = "REFERENCES"
    context_predicates = ("PART_OF",)
    event_schema = _SCHEMA
    qualifies: ClassVar = {_DAY: "加班", _REST: "加班"}
    invalidates: ClassVar[dict[str, tuple[str, ...]]] = {_DAY: (_REST,)}
    questions: ClassVar[dict[str, str]] = {
        _DAY: "那天是工作日延时、休息日加班，还是法定休假日加班？只看星期几还不能确定。",
        _REST: "公司已经安排补休，还是明确说不能安排？暂时没补休，还不能说明公司无法安排。",
    }
    labels: ClassVar[dict[str, str]] = {_DAY: "加班日类型", _REST: "是否安排补休"}
    values: ClassVar[dict[str, str]] = {
        "workday": "工作日延时",
        "rest_day": "休息日",
        "holiday": "法定休假日",
    }
    corrections: ClassVar = {
        "holiday": "不对，是法定节假日",
        "rest_day": "不对，是休息日",
        "workday": "不对，是工作日延时",
    }
    choices: ClassVar[dict[str, tuple[str, ...]]] = {
        _DAY: ("工作日延时", "是休息日", "法定节假日", "不清楚"),
        _REST: ("公司已安排补休", "公司明确说不能补休", "不清楚"),
    }
    hypotheses = (
        Hypothesis(_TOPIC, {_DAY: "workday"}),
        Hypothesis(_TOPIC, {_DAY: "holiday"}),
        Hypothesis(_TOPIC, {_DAY: "rest_day", _REST: True}),
        Hypothesis(_TOPIC, {_DAY: "rest_day", _REST: False}),
    )

    @staticmethod
    def matches(text: str) -> bool:
        if not _OVERTIME.search(text):
            return False
        if re.search("签.*合同|合同.*签|辞退|离职|入职|不用来|年休假|年假", text):
            return False
        return bool(
            re.search(
                "加班费|加班工资|工资|几倍|补休|调休|怎么算|休息日|工作日|法定|周末|(?:周|星期)[六日天]",
                text,
            )
        )

    @staticmethod
    def parse(text: str, pending: str | None, started: bool) -> Observation:
        if _OTHER_HOURS.search(text):
            return Observation(
                {},
                stop="这类工时安排需要单独核对。建议先确认岗位适用的工时制度和审批情况。",
            )
        if re.search(
            r"假如|如果|假设|要是|可能|好像|听说|据说|朋友|同事|自愿|自行|自己留下|没人要求"
            r"|自己加班|没(?:有)?人安排|不是(?:公司|老板|单位)安排|不(?:用|需要|想|打算)?加班"
            r"|(?:没(?:有)?|未)(?:在)?(?:工作日|休息日|法定节假日|周[六日天末])?加班(?!费|工资)"
            r"|(?:不用|没有|未|没)(?:安排|要求|让)我|不确定是否加班|多次加班|另一次|另一家",
            text,
        ):
            return Observation({}, stop=_UNSUPPORTED)
        if not started and not _OVERTIME.search(text):
            return Observation({}, stop=_UNSUPPORTED)
        frames = []
        for clause in re.finditer(r"[^，,。；;！？!?\n]+", text):
            source = Span(clause.start(), clause.end(), clause[0])
            frames.extend(_frames(source, pending, started))
        for negated in re.finditer(
            r"(?:不是在|不是|并非|不算)(" + _DAY_RE.pattern + r")", text
        ):
            stated = {f.value for f in frames if f.what == "加班日期性质"}
            if _DAYS[negated[1]] in stated:
                return Observation(
                    {}, conflict="这一天的排班有两种说法，请先核对当天的安排。"
                )
            if started and not stated:
                frames.append(
                    Frame(
                        "加班日期性质",
                        Span(negated.start(), negated.end(), negated[0]),
                        polarity="unknown",
                    )
                )
        if not frames and (started or not _OVERTIME.search(text)):
            return Observation({}, stop=_UNSUPPORTED)
        return Observation({}, intent=_TOPIC, extraction=Extraction(tuple(frames)))

    @staticmethod
    def check(facts):
        return ""

    @staticmethod
    def reply(topic: str, evidence: tuple[Node, ...], facts: dict) -> Answer | None:
        if topic != _TOPIC:
            return None
        article = next(
            (
                n
                for n in evidence
                if n.kind == "Article"
                and n.name == "劳动法第四十四条"
                and dict(n.properties).get("document_id") == "labor"
                and n.sources == (_SOURCE,)
                and digest(n.description) == _BODY
            ),
            None,
        )
        if not article:
            return None
        day = facts.get(_DAY)
        if day == "workday":
            message = "工作日延时部分的工资报酬不低于正常工作时间工资的 150%。"
        elif day == "holiday":
            message = (
                "法定休假日的加班报酬不低于正常工作时间工资的 300%，不能用补休替代。"
            )
        elif day == "rest_day" and facts.get(_REST) is False:
            message = "休息日又不能安排补休的，加班报酬不低于正常工作时间工资的 200%。"
        elif day == "rest_day" and facts.get(_REST) is True:
            message = "休息日加班已经安排补休的，可以先核对补休日期和时长。仅凭休息日加班，不能认定还应另付双倍工资。"
        else:
            return None
        item = {"workday": "一", "rest_day": "二", "holiday": "三"}[day]
        clause = re.search(rf"（{item}）[^；。]+", article.description)
        if not clause:
            return None
        return Answer(
            "如果你实行标准工时制，且这次是单位安排的加班，" + message,
            (article.id,),
            ((article.id, clause[0]),),
        )
