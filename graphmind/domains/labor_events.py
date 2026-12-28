"""Conservative, clause-level Chinese extraction for the single-contract pilot."""

from __future__ import annotations

import re
from dataclasses import replace

from graphmind.dialogue import Observation
from graphmind.events import (
    Connection,
    EventSchema,
    EventType,
    Extraction,
    Frame,
    Participant,
    Span,
    When,
)

SCHEMA = EventSchema(
    "labor_rights",
    {
        "签订合同": EventType(frozenset({"签约方"}), "signed"),
        "取得合同文本": EventType(frozenset({"交付方", "接收方"}), "received"),
        "持有合同": EventType(frozenset({"持有人"})),
        "到岗通知": EventType(frozenset({"通知方", "接收方", "转达方", "抄送对象"})),
        "工作": EventType(frozenset({"员工"})),
        "入职": EventType(frozenset({"员工"})),
        "加班": EventType(frozenset({"员工"})),
        "离职": EventType(frozenset({"员工"})),
    },
    frozenset({"before", "causes"}),
)

UNSUPPORTED = "这段话我没太听明白。能先说说你在这家公司遇到的事吗？如果涉及另一份合同，请另开一段对话。"
_CONTRACT = r"(?:这份|一份)?(?:书面)?(?:劳动)?合同(?:文本|副本)?"
_TIME = (
    r"(?:(?:\d{4}年|去年|今年|明年)?\d{1,2}月(?:\d{1,2}[日号])?"
    r"|\d{4}-\d{1,2}-\d{1,2}|(?:上|下|这|本)个?月(?:初|底)?"
    r"|(?:上|下|这|本)?周[一二三四五六日天]?|前天|昨天|今天|明天|后天|去年|今年|刚才)"
    r"(?:上午|下午|晚上|早上)?"
)
_DURATION = r"[零一二三四五六七八九十百两半\d]+个?(?:小时|月|天|周|年)"
_SENDER = r"用人单位|公司|单位|老板|主管|人事|HR"
_ACTOR = rf"我和公司|公司和我|我们双方|双方|我们|我|{_SENDER}"
# A named intermediary is a participant. A channel such as 微信 stays in How.
_THIRD = r"人事部|人事|HR|主管|经理|工会|同事|部门负责人"
_RELAY = rf"(?:通过|经由|委托)({_THIRD})"
_CC = r"(?:并|同时)?抄送(?:了)?(?:给)?"
_HOW = r"(?:通过|用|以|发)?(?:微信|短信|电话|邮件|钉钉|口头|当面|线上|线下|电子签名|书面形式)(?:的方式)?"
# Only consume a place before a recognized boundary. Never strip arbitrary prefixes.
_PLACE = r"(?:[\u4e00-\u9fff]{2,7}(?:市|区|县|省|办公室|门店|工厂)|办公室|[\u4e00-\u9fff]{2,3}?)(?<![没未不想要被])"
_WHERE = rf"在(?P<place>{_PLACE})(?={_HOW}|{_RELAY}|{_ACTOR}|{_TIME}|工作|入职|离职|加班|签|没|未|还|从来|一直|已经|不确定|不知道|和公司|通知|告诉|让|说|跟我|对我|因|以)"
_REASON = r"(?:因为|由于|因)(?P<reason>[^，,。；;]{1,24}?)(?=，|,|所以|我和公司|老板|主管|人事|通知|让我|告诉我|通过|入职|离职|加班|签了|我在|下个?月|明天)"
_NOTICE = re.compile(
    rf"(?:让(?P<ask>我)|(?:通知|告诉)(?P<to>我)|(?:跟|对)(?P<tell>我)说|说(?:让(?P<target>我))?)"
    rf"[，,：:]*[「“\"]?(?P<content>(?:(?:因为|由于|因)(?P<reason>[^，,。；;]{{1,24}})[，,])?"
    rf"(?:从)?(?P<effective>{_TIME})?(?:开始|起)?"
    r"(?:暂时)?(?:不用|不必|不需要|别|不要)(?:再)?(?:来|到岗|来上班|上班|过来)了?)[」”\"]?"
    rf"(?:[，,]?\s*{_CC}(?P<cc>{_THIRD}))?"
)
# A trailing request is a goal, never evidence that an event took place.
_REQUEST = re.compile(
    r"[，,。；;]\s*(?P<goal>我?该?怎么办|这算(?:是)?辞退吗|我该怎么做|可以查哪些条文)[？?]?\s*$"
)
_SPLIT = re.compile(
    r"然后|随后|后来|之后|接着|所以|因此|但是|但|不过|而且|可是|[，,。！!；;\n]+"
)
_SKIP = {"不对", "我说错了", "说错了", "更正一下", "其实"}
_SHORT = {
    "affirmed": {"是", "是的", "有", "对", "嗯"},
    "denied": {"否", "没有", "没", "不是"},
    "unknown": {"不知道", "不确定", "不清楚", "不记得了", "忘了", "记不清了"},
}
_RULES = (
    (
        "签订合同",
        "unknown",
        r"(?:不确定|不记得|不知道|不清楚)(?:自己)?(?:是否|有没有)?签(?:没签|过|了)?",
    ),
    (
        "签订合同",
        "denied",
        r"(?:还|一直|从来|根本)?(?:没|没有|未)签(?:过|订过|订|字|署)?",
    ),
    (
        "签订合同",
        "affirmed",
        r"(?:已经|确实|其实)?签(?:过|了|好了|过了|字了|订了|署了)",
    ),
    (
        "取得合同文本",
        "unknown",
        r"(?:不确定|不记得|不知道|不清楚)(?:是否|有没有)?(?:收到|拿到)",
    ),
    (
        "取得合同文本",
        "denied",
        r"(?:还|一直|从来)?(?:没|没有|未)(?:拿到|收到|领到|给我|发给我|交给我)(?:一份)?",
    ),
    (
        "取得合同文本",
        "affirmed",
        r"(?:已经)?(?:拿到|收到|领到|给了我|交给我|发给了我)(?:了)?(?:一份)?",
    ),
)


def _span(text, start, end):
    raw = text[start:end]
    return Span(
        start + len(raw) - len(raw.lstrip()),
        end - len(raw) + len(raw.rstrip()),
        raw.strip(),
    )


def _clauses(text):
    """Keep notification content and a prefixed reason together with their verb."""
    start = 0
    for sep in _SPLIT.finditer(text):
        part = text[start : sep.start()].strip()
        comma = sep[0] in {"，", ","}
        if comma and re.match(_CC, text[sep.end() :].lstrip()):
            continue
        if comma and re.search(
            r"(?:通知我|告诉我|说)(?:[，,：:]?[「“\"]?(?:因为|由于|因)[^，,。；;]{1,24})?$",
            part,
        ):
            continue
        reason = re.fullmatch(r"(?:因为|由于|因)([^，,]+)[，,]?", part)
        if reason and (comma or sep[0] in {"所以", "因此"}):
            # Keep a nominal reason with the action. Split two explicit actions.
            cause = reason[1].strip()
            has_marker = not comma or re.match(r"\s*(所以|因此)", text[sep.end() :])
            if not has_marker or not _parse_clause(Span(0, len(cause), cause)):
                continue
        if part and part not in _SKIP:
            yield _span(text, start, sep.start())
        start = sep.end()
    if text[start:].strip() and text[start:].strip() not in _SKIP:
        yield _span(text, start, len(text))


def _person(role, name):
    if not name:
        return ()
    entity = {"单位": "公司", "用人单位": "公司", "HR": "人事"}.get(name, name)
    return (Participant(role, entity, name),)


def _contract_event(body, actor, source):
    employer = actor and re.fullmatch(_SENDER, actor)
    if employer and re.fullmatch(
        r"(?:一直|还|从来)?(?:没|没有|未)(?:和我|跟我|与我|给我)签(?:订|署|过)?"
        + _CONTRACT,
        body,
    ):
        who = _person("签约方", actor) + _person("签约方", "我")
        return Frame("签订合同", source, who, polarity="denied")
    if employer and not re.search("给了?我", body):
        return None
    if actor and not employer and "给" in body:
        return None
    if re.fullmatch(r"(?:手上|手里)?(?:没有|没|找不到)" + _CONTRACT, body):
        return Frame("持有合同", source, _person("持有人", actor), polarity="denied")
    body = re.sub("^" + _CONTRACT + "|(?:" + _CONTRACT + "|副本|文本)$", "", body)
    for what, polarity, pattern in _RULES:
        if not re.fullmatch(pattern, body):
            continue
        if what == "签订合同":
            who = tuple(
                p for name in actor.split("和") for p in _person("签约方", name)
            )
        elif "给" in body:
            who = _person("交付方", actor) + _person("接收方", "我")
        else:
            who = _person("接收方", actor)
        return Frame(what, source, who, polarity=polarity)
    return None


def _parse_clause(source: Span) -> Frame | None:
    # A correction may run straight into the subject without punctuation.
    # Keep the full original span for provenance and all uncertainty checks.
    body = re.sub(r"^(?:其实|更正一下|不对)(?=我|公司|单位|用人单位)", "", source.text)
    # The prefix fields can occur in different orders. No free-text substring
    # matching of the remaining action, especially for negatives and questions.
    fields = {}
    patterns = {
        "actor": _ACTOR,
        "occurred": _TIME,
        "where": _WHERE,
        "how": _HOW,
        "relay": _RELAY,
        "why": _REASON,
        "grounds": r"以(.{1,24}?)为由",
    }
    while body:
        for key, pattern in patterns.items():
            if key in fields or not (match := re.match(pattern, body)):
                continue
            fields[key] = match[1] if match.groups() else match[0]
            body = body[match.end() :].lstrip()
            if key == "why":
                body = body.lstrip("，, ").removeprefix("所以").lstrip()
            break
        else:
            break
    if "grounds" in fields:
        if "why" in fields:
            return None
        fields["why"] = fields.pop("grounds")
    actor = fields.pop("actor", "")
    if actor == "我" and body.startswith("和公司"):
        actor = "我和公司"
        body = body.removeprefix("和公司").lstrip()
    when = When(occurred=fields.pop("occurred", None))
    relay = fields.pop("relay", None)
    if match := _NOTICE.fullmatch(body):
        if not re.fullmatch(_SENDER, actor):
            return None
        recipient = match["ask"] or match["to"] or match["tell"] or match["target"]
        if match["reason"]:
            if "why" in fields:
                return None
            fields["why"] = match["reason"]
        return Frame(
            "到岗通知",
            source,
            _person("通知方", actor)
            + _person("接收方", recipient)
            + _person("转达方", relay)
            + _person("抄送对象", match["cc"]),
            when=replace(when, effective=match["effective"]),
            mode="reported",
            content=match["content"],
            **fields,
        )
    if relay:
        # A relay prefix alone cannot establish a different employment event.
        return None
    if match := re.fullmatch(rf"(入职|离职|加班|工作)(?:了?({_DURATION}))?了?", body):
        if actor not in {"", "我", "我们"}:
            return None
        return Frame(
            match[1],
            source,
            _person("员工", actor),
            when=replace(when, duration=match[2]),
            **fields,
        )
    event = _contract_event(re.sub(r"\s+", "", body), actor, source)
    return replace(event, when=when, **fields) if event else None


def observe(text: str, pending: str | None, started: bool) -> Observation:
    if re.fullmatch(r"劳动合同(?:应该|应)?由谁保管[？?]?", text.strip()):
        return Observation({}, intent="劳动合同")
    request = _REQUEST.search(text)
    if request:
        text = text[: request.start()]
    if not text.strip() or re.search(
        r"上一家|之前的公司|前公司|另一|别的|上份|上一份|两份|第二份|如果|假如|假设|可能|好像|听说|[？?]",
        text,
    ):
        return Observation({}, stop=UNSUPPORTED)
    parts = list(_clauses(text))
    frames, links = [], []
    for i, part in enumerate(parts):
        event = None
        if pending and len(parts) == 1:
            for polarity, answers in _SHORT.items():
                if part.text in answers:
                    what = next(
                        k for k, v in SCHEMA.kinds.items() if v.condition == pending
                    )
                    event = Frame(what, part, polarity=polarity)
                    break
        # An explicit cause may itself be an event.
        if i + 1 < len(parts) and re.search(
            "所以|因此", text[part.end : parts[i + 1].start]
        ):
            prefix = re.match(r"因为|由于", part.text)
            if prefix:
                event = _parse_clause(_span(text, part.start + prefix.end(), part.end))
        event = event or _parse_clause(part)
        if event is None:
            return Observation({}, stop=UNSUPPORTED)
        if frames:
            gap = _span(text, frames[-1].source.end, part.start)
            relation = None
            if re.search("所以|因此", gap.text):
                relation = "causes"
            elif re.search("然后|随后|后来|之后|接着", gap.text):
                relation = "before"
            if relation and event.polarity == frames[-1].polarity == "affirmed":
                links.append(Connection(i - 1, relation, i, gap))
        frames.append(event)
    if not frames:
        return Observation({}, stop=UNSUPPORTED)
    extraction = Extraction(tuple(frames), tuple(links))
    contract = [
        f for f in frames if SCHEMA.kinds[f.what].condition or f.what == "持有合同"
    ]
    notice = any(f.what == "到岗通知" for f in frames)
    asks_termination = bool(request and "辞退" in request["goal"])
    if asks_termination and not notice:
        return Observation({}, stop=UNSUPPORTED)
    if contract:
        if not started and not any("合同" in f.source.text for f in contract):
            return Observation({}, stop=UNSUPPORTED)
        if started and all(f.what == "持有合同" for f in contract):
            return Observation({}, stop="请说明签过没有、是否曾经拿到过文本。")
        if not asks_termination:
            return Observation({}, extraction=extraction, intent="合同签订与交付")
    if notice:
        return Observation(
            {},
            extraction=extraction,
            intent="是否结束用工" if asks_termination else "到岗通知",
            record_only="单凭这句话还不能确定公司要辞退你，也可能只是暂时不用上班。建议再跟对方确认一下，之后还需不需要回来上班。",
        )
    return Observation(
        {},
        extraction=extraction,
        intent="任职经历",
        record_only="你可以接着说说，公司有没有和你签过劳动合同，或者后来又通知了你什么。",
    )
