"""Scoped rules for lists, duration bands and applications in labor regulations.

References use the normalized text, not a document number. Only structurally
linked fragments may contribute evidence to another fragment.
"""

import re

from graphmind.ontology import draft, ref

_N = r"[0-9零〇一二两三四五六七八九十百千万]+"
_PERIOD = rf"{_N}(?:个?月|年|日|天|个?工作日)内"
_ITEM = re.compile(r"^[（(][一二三四五六七八九十百0-9]+[）)](?P<body>.+)$")
_BAND = re.compile(
    rf"(?:(?P<worker>职工|劳动者)累计工作)?"
    rf"(?P<range>已?满{_N}年(?:不满{_N}年)?)的，"
    rf"(?P<action>年休假)(?P<days>{_N}天)"
)
_WAGE_HEADER = re.compile(
    r"有下列情形之一的，(?P<payer>用人单位|单位)(?P<cue>应当|必须)"
    r"按照下列标准支付高于(?P<worker>劳动者|职工)正常工作时间工资的工资报酬[：:]"
)
_WAGE_ITEM = re.compile(
    rf"(?P<when>[^，]+的)，(?P<verb>支付)"
    rf"(?P<floor>(?:不低于|不少于)(?P<base>工资|本人工资)的(?:百分之{_N}|\d+[%％]))"
    rf"的(?P<object>工资报酬|工资)"
)
# The affected party can differ from the holder of the right to terminate.
_END_HEADER = re.compile(
    r"(?P<party>劳动者|用人单位)有下列情形之一的，"
    r"(?P<actor>用人单位|劳动者)(?P<cue>可以|不得)"
    r"(?P<ground>依[据照]本法第[一二三四五六七八九十百条、第]+的规定)?"
    r"(?P<verb>解除)(?P<object>劳动合同)[：:]"
)
_PAYMENT_HEADER = re.compile(
    r"有下列情形之一的，(?P<payer>用人单位|单位)(?P<cue>应当|必须)"
    r"向(?P<worker>劳动者|职工)(?P<verb>支付)(?P<object>经济补偿|赔偿金|劳动报酬)[：:]"
)
_BENEFIT_HEADER = re.compile(
    r"(?P<worker>工伤职工|职工|劳动者)有下列情形之一的，"
    r"(?P<cue>停止|不|可以)(?P<basis>按照国家规定)?"
    r"(?P<verb>享受)(?P<object>当年的年休假|工伤保险待遇|生育津贴)[：:]"
)
_RECOGNITION_HEADER = re.compile(
    r"(?P<worker>职工|劳动者)(?P<condition>符合本条例[^，]+的规定，但是)?"
    r"(?:有下列情形之一的|因下列情形之一导致本人在工作中伤亡的)，"
    r"(?P<cue>应当|不得|不)?(?P<verb>认定为|视同)(?P<object>工伤(?:或者视同工伤)?)[：:]"
)


_MUTUAL_HEADER = re.compile(
    r"有下列情形之一的，(?P<basis>依照劳动合同法规定的条件、程序)，"
    r"(?P<actor>用人单位|劳动者)(?P<cue>可以)与(?P<other>劳动者|用人单位)(?P<verb>解除)"
    r"(?P<fixed>固定期限劳动合同)、(?P<open>无固定期限劳动合同)或者"
    r"(?P<task>以完成一定工作任务为期限的劳动合同)[：:]"
)
_NOTICE_HEADER = re.compile(
    rf"有下列情形之一的，(?P<actor>用人单位)(?P<notice>提前{_N}日以书面形式通知劳动者本人)"
    rf"或者(?P<pay>额外支付劳动者{_N}个月工资)后，(?P<cue>可以)(?P<verb>解除)(?P<object>劳动合同)[：:]"
)
_NOTICE_ONLY_HEADER = re.compile(
    rf"有下列情形之一的，(?P<actor>用人单位)(?P<cue>可以)(?P<verb>解除)(?P<object>劳动合同)，"
    rf"但是应当(?P<notice>提前{_N}日以书面形式通知劳动者本人)[：:]"
)
_CHALLENGE_HEADER = re.compile(
    rf"(?P<actor>用人单位)(?P<basis>有证据证明本法第[一二三四五六七八九十百]+条规定的仲裁裁决有下列情形之一)，"
    rf"(?P<cue>可以)自(?P<origin>收到仲裁裁决书之日)起(?P<time>{_PERIOD})向"
    rf"(?P<area>劳动争议仲裁委员会所在地)的(?P<office>中级人民法院)"
    rf"(?P<verb>申请撤销)(?P<object>裁决)[：:]"
)


def _span(row, match, group):
    return ref(row, match[group], start=match.start(group))


def _branches(lead, row, item):
    """Anchor each branch in its item, including when the verb is in the header."""
    body = item["body"]
    if header := _WAGE_HEADER.fullmatch(lead.text):
        clause = _WAGE_ITEM.fullmatch(row.text, item.start("body"))
        if not clause:
            return
        args = [
            ("支付义务人", _span(lead, header, "payer")),
            ("报酬享有人", _span(lead, header, "worker")),
            ("给付对象", _span(row, clause, "object")),
            ("前置条件", _span(row, clause, "when")),
            ("比例下限", _span(row, clause, "floor")),
            ("计算基数", _span(row, clause, "base")),
        ]
        if day := re.search(r"法定休假日|法定节假日|休息日|工作日", clause["when"]):
            args.append(("日期性质", ref(row, day[0])))
        yield draft(
            row,
            "义务",
            _span(row, clause, "verb"),
            args,
            cue=_span(lead, header, "cue"),
        )
    elif header := _END_HEADER.fullmatch(lead.text):
        forbidden = header["cue"] == "不得"
        args = [
            (
                "禁止行为约束人" if forbidden else "行为实施人",
                _span(lead, header, "actor"),
            ),
            ("保护对象" if forbidden else "受影响人", _span(lead, header, "party")),
            ("行为对象", _span(lead, header, "object")),
            ("前置条件", ref(row, body)),
        ]
        if header["ground"]:
            args.append(("限定依据", _span(lead, header, "ground")))
        yield draft(
            row,
            "禁止" if forbidden else "许可",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
        )
    elif header := _MUTUAL_HEADER.fullmatch(lead.text):
        args = [
            ("行为实施人", _span(lead, header, "actor")),
            ("共同参与方", _span(lead, header, "other")),
            ("规范依据", _span(lead, header, "basis")),
            ("前置条件", ref(row, body)),
            *(("行为对象", _span(lead, header, k)) for k in ("fixed", "open", "task")),
        ]
        yield draft(
            row,
            "许可",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
            alternatives=("行为对象",),
        )
    elif header := _NOTICE_HEADER.fullmatch(lead.text) or _NOTICE_ONLY_HEADER.fullmatch(
        lead.text
    ):
        # The payment alternative is a substitute for notice, not for a
        # qualifying reason. Keep the item outside the alternative group.
        args = [
            ("行为实施人", _span(lead, header, "actor")),
            ("受影响人", ref(lead, "劳动者")),
            ("行为对象", _span(lead, header, "object")),
            ("前置条件", ref(row, body)),
            ("办理方式", _span(lead, header, "notice")),
        ]
        alternatives = ()
        if header.groupdict().get("pay"):
            args.append(("办理方式", _span(lead, header, "pay")))
            alternatives = ("办理方式",)
        yield draft(
            row,
            "许可",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
            alternatives=alternatives,
        )
    elif header := _CHALLENGE_HEADER.fullmatch(lead.text):
        args = [
            ("申请人", _span(lead, header, "actor")),
            ("受理部门", _span(lead, header, "office")),
            ("申请事项", _span(lead, header, "object")),
            ("前置条件", _span(lead, header, "basis")),
            ("前置条件", ref(row, body)),
            ("办理期限", _span(lead, header, "time")),
            ("起算时间", _span(lead, header, "origin")),
            ("办理地域", _span(lead, header, "area")),
        ]
        yield draft(
            row,
            "许可",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
        )
    elif header := _PAYMENT_HEADER.fullmatch(lead.text):
        args = [
            ("支付义务人", _span(lead, header, "payer")),
            ("款项受领人", _span(lead, header, "worker")),
            ("给付对象", _span(lead, header, "object")),
        ]
        # Preserve commas inside an exception and separate it from the operative condition.
        if exception := re.fullmatch(r"(除.+?外)，(.+)", body):
            args.extend(
                [
                    ("例外条件", ref(row, exception[1])),
                    ("前置条件", ref(row, exception[2])),
                ]
            )
        else:
            args.append(("前置条件", ref(row, body)))
        yield draft(
            row,
            "义务",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
        )
    elif header := _BENEFIT_HEADER.fullmatch(lead.text):
        allowed = header["cue"] == "可以"
        args = [
            ("权利人" if allowed else "受影响人", _span(lead, header, "worker")),
            ("行为对象", _span(lead, header, "object")),
            ("前置条件", ref(row, body)),
        ]
        if header["basis"]:
            args.append(("规范依据", _span(lead, header, "basis")))
        yield draft(
            row,
            "许可" if allowed else "权利排除",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue"),
        )
    elif header := _RECOGNITION_HEADER.fullmatch(lead.text):
        args = [
            ("受影响人", _span(lead, header, "worker")),
            ("行为对象", _span(lead, header, "object")),
            ("前置条件", ref(row, body)),
        ]
        if header["condition"]:
            args.append(
                ("前置条件", ref(lead, header["condition"].removesuffix("，但是")))
            )
        if "导致本人在工作中伤亡" in lead.text:
            args.append(("前置条件", ref(lead, "导致本人在工作中伤亡")))
        yield draft(
            row,
            "认定排除" if header["cue"] in {"不得", "不"} else "认定",
            _span(lead, header, "verb"),
            args,
            cue=_span(lead, header, "cue") if header["cue"] else None,
        )


def _bands(parts):
    """Only propagate the shared worker over adjacent semicolon-delimited bands."""
    anchor = prev = None
    for row in parts:
        band = _BAND.fullmatch(row.text)
        if not band:
            anchor = None
            continue
        if band["worker"]:
            anchor = _span(row, band, "worker")
        elif not anchor or row.node.description[prev.end : row.start] not in (
            "；",
            ";",
        ):
            anchor = None
            continue
        prev = row
        yield draft(
            row,
            "权利",
            _span(row, band, "action"),
            [
                ("权利人", anchor),
                ("工龄区间", _span(row, band, "range")),
                ("休假天数", _span(row, band, "days")),
            ],
        )


# Applicant lists occur before or after the deontic marker. Separate slot
# positions keep “未…提出” and “用人单位所在地” outside the applicant set.
_APPLICANT = r"工伤职工|近亲属|工会组织|用人单位|所在单位|职工|劳动者"
_APPLICATION = re.compile(
    rf"(?:(?P<condition>[^，]+)，)?"
    rf"(?P<actors>(?:{_APPLICANT})(?:(?:或者|或|、)其?(?:{_APPLICANT}))*)"
    rf"(?P<mandatory>应当|必须)?[自在]"
    rf"(?P<origin>[^，]{{1,36}}?之日)起(?P<limit>{_PERIOD})，?"
    rf"(?P<permission>可以|有权)?(?P<direct>直接)?向"
    rf"(?P<area>(?:(?:用人单位|单位)所在地)?统筹地区)?"
    rf"(?P<office>社会保险行政部门|劳动保障行政部门)"
    rf"(?P<act>提出(?P<object>工伤认定申请))"
)
_EXTENSION = re.compile(
    r"(?P<reason>遇有特殊情况)，"
    r"(?P<approval>经报(?:社会保险行政部门|劳动保障行政部门)同意)，"
    r"(?P<result>申请时限可以(?:适当)?延长)"
)


def _application(row, following):
    m = _APPLICATION.fullmatch(row.text)
    if not m or bool(m["mandatory"]) == bool(m["permission"]):
        return
    applicants = [
        ref(row, a[0], start=m.start("actors") + a.start())
        for a in re.finditer(_APPLICANT, m["actors"])
    ]
    origins = [
        ref(row, a[0], start=m.start("origin") + a.start())
        for a in re.finditer(r"(?:^|(?<=或者))[^或]+?之日", m["origin"])
    ]
    if "或者".join(a.text for a in origins) != m["origin"]:
        # Preserve an unfamiliar compound start event intact.
        origins = [_span(row, m, "origin")]
    args = [
        *(("申请人", a) for a in applicants),
        ("申请事项", _span(row, m, "object")),
        ("受理部门", _span(row, m, "office")),
        *(("起算时间", a) for a in origins),
        ("办理期限", _span(row, m, "limit")),
    ]
    if m["condition"]:
        args.append(("前置条件", _span(row, m, "condition")))
        if m["condition"].startswith("职工发生"):
            args.append(("受影响人", ref(row, "职工")))
    if m["area"]:
        args.append(("办理地域", _span(row, m, "area")))
    if m["direct"]:
        args.append(("办理方式", ref(row, row.text[m.start("direct") :])))
    # Same paragraph, immediately following explicit extension only. The
    # procedure/extension never migrates to a worker's fallback application.
    if (
        m["mandatory"]
        and following
        and row.locator == following.locator
        and row.node.description[row.end : following.start] == "。"
        and (extra := _EXTENSION.fullmatch(following.text))
    ):
        args.extend(
            [
                ("例外条件", _span(following, extra, "reason")),
                ("延期程序", _span(following, extra, "approval")),
                ("延期结果", _span(following, extra, "result")),
            ]
        )
    alternatives = tuple(
        role
        for role, values in (("申请人", applicants), ("起算时间", origins))
        if len(values) > 1
    )
    mode = "义务" if m["mandatory"] else "权利" if m["permission"] == "有权" else "许可"
    yield draft(
        row,
        mode,
        _span(row, m, "act"),
        args,
        cue=_span(row, m, "mandatory" if m["mandatory"] else "permission"),
        alternatives=alternatives,
    )


_ALL_BENEFITS = re.compile(
    r"(?:具备下列条件的失业人员|失业人员符合下列条件的)，"
    r"(?P<cue>可以)?(?:从(?P<fund>失业保险基金)中)?(?P<verb>领取)(?P<object>失业保险金)[：:]"
)
_ALL_DOCUMENTS = re.compile(
    r"提出(?P<object>工伤认定申请)(?P<cue>应当)(?P<verb>提交)下列材料[：:]"
)


def _conjunction(lead, parts):
    benefit = _ALL_BENEFITS.fullmatch(lead.text)
    documents = _ALL_DOCUMENTS.fullmatch(lead.text)
    if not (benefit or documents):
        return
    children = []
    prev = lead
    for row in parts:
        if row.parent != lead.start:
            continue
        # A missing or wrapped item must not weaken a conjunction.
        if lead.node.description[prev.end : row.start].strip(" ；;"):
            return
        item = _ITEM.fullmatch(row.text)
        if not item:
            return
        children.append(_span(row, item, "body"))
        prev = row
    if not children or not lead.node.description[prev.end :].startswith("。"):
        return
    if benefit:
        args = [
            ("权利人", ref(lead, "失业人员")),
            ("给付对象", _span(lead, benefit, "object")),
            *(("前置条件", condition) for condition in children),
        ]
        if benefit["fund"]:
            args.append(("资金来源", _span(lead, benefit, "fund")))
        yield draft(
            lead,
            "许可" if benefit["cue"] else "权利",
            _span(lead, benefit, "verb"),
            args,
            cue=_span(lead, benefit, "cue") if benefit["cue"] else None,
        )
    else:
        # A required document may itself contain “或者”. Preserve the inner
        # choice verbatim without treating the outer list as alternatives.
        args = [
            ("申请事项", _span(lead, documents, "object")),
            *(("行为对象", material) for material in children),
        ]
        yield draft(
            lead,
            "义务",
            _span(lead, documents, "verb"),
            args,
            cue=_span(lead, documents, "cue"),
        )


# Time-bound remedies. A mention in a subordinate clause (e.g. a duty to
# notify someone that they can sue) cannot match this complete sentence.
_REMEDY = re.compile(
    rf"(?:(?P<condition>[^，]+的)，)?(?:劳动争议)?(?P<actor>劳动者|当事人|用人单位)"
    rf"(?P<objection>对[^，]*?仲裁裁决不服的，)?"
    rf"(?P<cue>可以)[自在](?P<origin>[^，]{{1,36}}之日)起(?P<time>{_PERIOD})，?"
    rf"(?:依法|就该劳动争议事项)?向(?:(?P<area>劳动争议仲裁机构所在地)的)?"
    rf"(?P<office>中级人民法院|人民法院)(?P<verb>提起诉讼|申请撤销)(?P<object>仲裁裁决)?"
)
_RESIGN = re.compile(
    rf"(?P<actor>劳动者)(?:在(?P<when>试用期内))?"
    rf"(?P<notice>(?P<time>提前{_N}日)(?:以书面形式)?通知(?P<other>用人单位))，"
    rf"(?P<cue>可以)(?P<verb>解除)(?P<object>劳动合同)"
)
_LATE = re.compile(
    r"(?P<condition>用人单位未在本条第[一二三四五六七八九十]+款规定的时限内提交工伤认定申请)，"
    r"(?P<period>在此期间)发生(?P<object>符合本条例规定的工伤待遇等有关费用)"
    r"(?P<cue>由)该(?P<actor>用人单位)(?P<verb>负担)"
)


def _standalone(row):
    if m := _REMEDY.fullmatch(row.text):
        cancellation = m["verb"] == "申请撤销"
        if bool(m["object"]) != cancellation or not (m["objection"] or m["condition"]):
            return
        args = [
            ("申请人" if cancellation else "行为实施人", _span(row, m, "actor")),
            ("受理部门", _span(row, m, "office")),
            ("起算时间", _span(row, m, "origin")),
            ("办理期限", _span(row, m, "time")),
        ]
        if m["condition"]:
            args.append(("前置条件", _span(row, m, "condition")))
        if m["objection"]:
            args.append(
                ("前置条件", ref(row, m["objection"][:-1], start=m.start("objection")))
            )
        if m["area"]:
            args.append(("办理地域", _span(row, m, "area")))
        if m["object"]:
            args.append(("申请事项", _span(row, m, "object")))
        yield draft(row, "许可", _span(row, m, "verb"), args, cue=_span(row, m, "cue"))
    elif m := _RESIGN.fullmatch(row.text):
        args = [
            ("行为实施人", _span(row, m, "actor")),
            ("告知对象", _span(row, m, "other")),
            ("行为对象", _span(row, m, "object")),
            ("前置条件", _span(row, m, "notice")),
            ("办理期限", _span(row, m, "time")),
        ]
        if m["when"]:
            args.append(("适用期间", _span(row, m, "when")))
        if "书面形式" in m["notice"]:
            args.append(("办理方式", ref(row, "书面形式")))
        yield draft(row, "许可", _span(row, m, "verb"), args, cue=_span(row, m, "cue"))
    elif m := _LATE.fullmatch(row.text):
        yield draft(
            row,
            "责任分配",
            _span(row, m, "verb"),
            [
                ("责任承担人", _span(row, m, "actor")),
                ("前置条件", _span(row, m, "condition")),
                ("适用期间", _span(row, m, "period")),
                ("行为对象", _span(row, m, "object")),
            ],
            cue=_span(row, m, "cue"),
        )


def find(parts):
    # Explicit header pointer, never “nearest subject in the same article”.
    leads = {}
    for i, row in enumerate(parts):
        if row.text.endswith(("：", ":")):
            leads[row.start] = row
            yield from _conjunction(row, parts)
        elif (
            row.parent is not None
            and row.parent in leads
            and (item := _ITEM.match(row.text))
        ):
            yield from _branches(leads[row.parent], row, item)
        elif row.text.endswith("提出工伤认定申请"):
            yield from _application(row, parts[i + 1] if i + 1 < len(parts) else None)
        elif row.parent is None:
            yield from _standalone(row)
    yield from _bands(parts)
