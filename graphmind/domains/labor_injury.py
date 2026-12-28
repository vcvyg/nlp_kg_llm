"""Time to file for work injury recognition, not eligibility or a due-date calculator."""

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

_TOPIC = "申请工伤认定"
_INTENT = "工伤认定申请时限"
_WHO, _KIND = "applicant", "injury_type"
_ROLES = {
    "employer": ("用人单位", "所在单位", "单位", "公司", "企业"),
    "worker": (
        "我自己",
        "我本人",
        "职工本人",
        "工伤职工",
        "本人",
        "自己",
        "职工",
        "员工",
        "我",
    ),
    "relative": ("近亲属",),
    "union": ("工会组织", "工会"),
}
_ORIGINS = {
    "accident": "事故伤害发生之日",
    "occupational": "依法被诊断、鉴定为职业病之日",
}
_ROLE = re.compile(
    "|".join(
        sorted((n for names in _ROLES.values() for n in names), key=len, reverse=True)
    )
)
_CAUSE = re.compile(r"职业病|事故伤害|事故|受伤|摔伤|砸伤|撞伤|划伤|扭伤")
_APPLICATION = re.compile(r"申请|申报|报工伤|认定申请|提交|提出|办理")
_TIMING = re.compile(
    r"多久|多长|多少天|几天|何时|时效|什么时候|多晚|时限|期限|时间|限期|最迟|截止|过期|超期|逾期|来得及|延期|延长|起算|哪天|晚了"
)
_UNKNOWN = re.compile("不清楚|不知道|不确定|记不清|没决定|还没定|忘了")
_OTHER = re.compile(
    r"出结果|多久能认定|多久认定|多久批|多久下来|审核|作出.{0,5}决定|受理后|"
    r"申请后|申请了.{0,4}多久|办理进度|赔偿|理赔|伤残|劳动能力|需要什么|哪些材料|能否认定|算不算工伤"
)
_UNSUPPORTED = "这里可以帮你核对提出工伤认定申请的时限。请说明准备由谁申请，以及涉及事故伤害还是职业病。"
# Exact source + edition + normalized body for the two reviewed provisions.
_RULE = (
    "工伤保险条例第十七条",
    "injury",
    Source(
        "https://wb.flk.npc.gov.cn/xzfg/PDF/9fd077a3f06e4ff5924edbdaa4dc6cd5.pdf",
        "2010-12-20",
        "《工伤保险条例》第十七条",
    ),
    "158266590cddc735ba123e04d56714a6abeb665904bb5cf65d90f83fcf84ff5a",
)
_EXCEPTION = (
    "工伤行政案件规定第七条",
    "spc3",
    Source(
        "https://wb.flk.npc.gov.cn/sfjs/PDF/5edf6759da164209b86341ff289e225f.pdf",
        "2014-06-18",
        "《最高人民法院关于审理工伤保险行政案件若干问题的规定》第七条",
    ),
    "7cf2a29cc3bb7dcd81ec7b28fa2b65908386cdee28846e65df1e20d2a7326653",
)


def _reviewed(evidence, rule):
    name, doc, source, checksum = rule
    return next(
        (
            n
            for n in evidence
            if n.kind == "Article"
            and n.name == name
            and dict(n.properties).get("document_id") == doc
            and n.sources == (source,)
            and digest(n.description) == checksum
        ),
        None,
    )


def _facts(source: Span, pending: str | None):
    part = source.text.strip()
    roles = list(_ROLE.finditer(part))
    causes = list(_CAUSE.finditer(part))
    if _UNKNOWN.search(part) or re.search("还是|或者|是不是", part):
        if causes or (not roles and pending == _KIND):
            yield Frame("伤害类型", source, polarity="unknown")
        elif roles or pending == _WHO or "谁" in part:
            yield Frame("申请主体", source, polarity="unknown")
        return

    applicants = []
    for role in roles:
        before, after = part[: role.start()], part[role.end() :]
        # An employer who did not file or a worker who was hurt is not
        # automatically the intended applicant.
        if before.endswith(("帮", "为", "给", "替", "向", "由我向")) or re.match(
            "没|未|不|拒绝|不给", after
        ):
            continue
        if not (
            re.match(
                r"(?:自己|本人|来|直接|可以|能|要|应当|应该|该|得|须|需要|想|准备|打算|应该在|应在|在|最迟|必须|"
                r"向.{1,6}部门|给我|帮我|为我|替我|多久|多长时间|多少天|几天|内|何时|工伤认定|工伤)"
                r"{0,5}(?:申请|申报|报工伤|提出|提交)",
                after,
            )
            or re.fullmatch(r"(?:是|由|是由|改由|换成|申请人是|申请主体是)?", before)
            and after in ("", "来", "来办", "本人")
            or before.endswith(("不是", "并非"))
        ):
            continue
        actor = next(k for k, v in _ROLES.items() if role[0] in v)
        applicants.append((role[0], actor, before.endswith(("不是", "并非"))))
    if not applicants and pending == _WHO and part in ("家人", "家属", "亲属", "朋友"):
        yield Frame("申请主体", source, polarity="unknown")
    for mention, value, negative in applicants:
        if negative:
            if all(item[2] for item in applicants):
                yield Frame("申请主体", source, polarity="unknown")
        else:
            yield Frame(
                "申请主体",
                source,
                (Participant("拟申请人", value, mention),),
                value=value,
            )
    # An illness report date is not evidence of a statutory diagnosis date.
    seen = set()
    for cause in causes:
        prefix = part[: cause.start()]
        kind = "occupational" if cause[0] == "职业病" else "accident"
        if re.search(
            r"(?:不是|并非|没有|未发生|没发生|没|不属于|未被诊断为|未确诊为)$", prefix
        ):
            if len(causes) == 1:
                yield Frame("伤害类型", source, polarity="unknown")
            continue
        if kind in seen:
            continue
        seen.add(kind)
        date = re.search(
            r"(?:\d{4}年)?\d{1,2}月\d{1,2}[日号]|昨天|今天|前天|上周[一二三四五六日]?",
            prefix,
        )
        place = re.search(r"在([\u4e00-\u9fff]{2,6}?)(?=上班|工作|发生)", prefix)
        dated = kind == "accident" or re.search("诊断为$|鉴定为$|确诊为$", prefix)
        yield Frame(
            "伤害类型",
            source,
            when=When(occurred=date[0] if date and dated else None),
            where=place[1] if place else None,
            content=cause[0],
            value=kind,
        )


class InjuryPolicy:
    taxonomy = TAXONOMY
    domain = "labor_rights"
    predicate = "REFERENCES"
    context_predicates = ("PART_OF",)
    event_schema = EventSchema(
        domain,
        {
            "申请主体": EventType(frozenset({"拟申请人"}), _WHO, frozenset(_ROLES)),
            "伤害类型": EventType(frozenset(), _KIND, frozenset(_ORIGINS)),
        },
    )
    labels: ClassVar = {_WHO: "拟申请人", _KIND: "伤害类型"}
    values: ClassVar = {
        "worker": "职工本人",
        "employer": "用人单位",
        "relative": "近亲属",
        "union": "工会组织",
        "accident": "事故伤害",
        "occupational": "职业病",
    }
    questions: ClassVar = {
        _WHO: "准备由单位、职工本人、近亲属，还是工会提出工伤认定申请？",
        _KIND: "这次申请涉及事故受伤，还是职业病？两种情况的起算点不同。",
    }
    choices: ClassVar = {
        _WHO: ("我自己申请", "单位申请", "近亲属申请", "工会申请", "不清楚"),
        _KIND: ("事故受伤", "职业病", "不确定"),
        "done": ("不对，由单位申请", "不对，由我自己申请", "更正，是职业病"),
    }
    hypotheses = tuple(
        Hypothesis(_TOPIC, {_WHO: who, _KIND: kind})
        for who in _ROLES
        for kind in _ORIGINS
    )

    @staticmethod
    def matches(text):
        return bool(
            re.search("工伤|职业病", text)
            and _TIMING.search(text)
            and (_APPLICATION.search(text) or "工伤认定" in text)
            and not _OTHER.search(text)
        )

    @staticmethod
    def parse(text: str, pending: str | None, started: bool) -> Observation:
        if (
            _OTHER.search(text)
            or re.search(
                "如果|假设|听说|据说|可能|同事|好像|另外一次|另一家|两起|两次|多次|疑似|怀疑",
                text,
            )
            or not started
            and not InjuryPolicy.matches(text)
        ):
            return Observation({}, stop=_UNSUPPORTED)
        frames = tuple(
            frame
            for m in re.finditer(r"[^，,。；;！？!?\n]+", text)
            for frame in _facts(Span(m.start(), m.end(), m[0]), pending)
        )
        if re.search("不是|并非", text):
            # “不是公司，是我自己” supplies the affirmative replacement in
            # the following clause. Do not count a negation as a second answer.
            frames = tuple(
                f
                for f in frames
                if not (
                    f.polarity == "unknown"
                    and re.search("不是|并非", f.source.text)
                    and any(g.what == f.what and g.value is not None for g in frames)
                )
            )
        if started and not frames:
            return Observation({}, stop=_UNSUPPORTED)
        return Observation({}, extraction=Extraction(frames), intent=_INTENT)

    @staticmethod
    def check(facts):
        return ""

    @staticmethod
    def reply(topic: str, evidence: tuple[Node, ...], facts: dict) -> Answer | None:
        who = facts.get(_WHO)
        start = _ORIGINS.get(facts.get(_KIND))
        if topic != _TOPIC or who not in _ROLES or not start:
            return None
        article = _reviewed(evidence, _RULE)
        if not article:
            return None
        paragraphs = article.description.split(" ")
        if who == "employer":
            return Answer(
                f"单位应当自{start}起30日内提出申请。遇有特殊情况，经报社会保险行政部门同意，申请时限可以适当延长。",
                (article.id,),
                ((article.id, paragraphs[0]),),
            )
        actor = InjuryPolicy.values[who]
        message = f"如果单位未按规定提出申请，{actor}可以自{start}起1年内直接提出工伤认定申请。"
        if who == "union":
            return Answer(message, (article.id,), ((article.id, paragraphs[1]),))
        exception = _reviewed(evidence, _EXCEPTION)
        if not exception:
            return None
        return Answer(
            message
            + "若因非职工或其近亲属自身的原因超期，被耽误的时间不计入申请期限。具体耽误原因和时长需核实。",
            (article.id, exception.id),
            (
                (article.id, paragraphs[1]),
                (exception.id, exception.description.split(" ")[0]),
            ),
        )
