"""High precision grammatical frames for labor provisions.

Only a locally licensed subject + operator + predicate opens a frame. A lexical
mention, subordinate verb, number or actor elsewhere in the sentence is never a
fallback subject. Lists and special cross-fragment constructions run separately.
"""

import re

from graphmind.ontology import draft, ref

from . import labor_actions

# Actors are grounded lexical identities supplied by the domain pass. In
# particular, a modal does not assign its role to every Who hit in a sentence.
_CONNECT = re.compile(r"、|及|与|和|以及")
_PRE_SUBJECT = re.compile(
    r"(?:但|但是|任何|各级|当地|原|县级以上|地方|本级|国务院|各|有关|全国|其他|同级|上级|设区的市级|行政区域内的|地方各级|本行政区域内的|其他有关|省级)*"
)
_AUX = re.compile(
    r"(?:也|均|还|亦|依法|同时|共同|依照本法规定|按照国家规定|仍|并|则)*$"
)
_CLAUSE = re.compile(r"[^，,]+")
_HEADER = re.compile(r"[（(][一二三四五六七八九十百\d]+[）)]|\d+[.．、]")
# Longest operators first, including negative outcomes in mandatory sentences.
_MODAL = re.compile(
    r"(?P<否定处理>(?:应当|应)?不予以?(?=受理|支持|认定|支付|执行|批准|登记))"
    r"|(?P<肯定处理>应予以?|(?:应当)?予以(?=支持|受理|执行|批准|认定))"
    r"|(?P<禁止>不得|不准|严禁|禁止|不应当|不可以)"
    r"|(?P<义务豁免>无需|无须|不必|不需要|免于)"
    r"|(?P<否定>不再|不(?=缴纳|享有|享受|承担|支付|参加|缴存))"
    r"|(?P<义务>必须|应当|应(?=在|自|由|于|按|向|以|及时|依法|支付|当场|告知))"
    r"|(?P<权利>享有|享受|有权)"
    r"|(?P<许可>可以)"
)
# The words inside a cue are not evidence for a second, nested obligation.
_REJECT = re.compile(
    r"不得不|不能不|不应当不|可以不|必须不|应当不(?!予)|未必|不无|不得再不"
)
_ROLE = {
    "禁止": "禁止行为约束人",
    "义务": "义务承担人",
    "权利": "权利人",
    "许可": "行为实施人",
    "责任分配": "责任承担人",
    "否定": "否定主体",
    "义务豁免": "否定主体",
    "肯定处理": "裁判主体",
    "否定处理": "裁判主体",
}
_PAY = {
    "支付",
    "发放",
    "给付",
    "补发",
    "补偿",
    "赔偿",
    "垫付",
    "先行支付",
    "清偿",
    "退还",
    "赔付",
    "加付",
}
_FEE = {"缴纳", "缴存", "补缴", "缴费", "代缴", "代扣代缴"}
_APPLY = {
    "申请",
    "申请仲裁",
    "提起仲裁",
    "提起诉讼",
    "申报",
    "提交",
    "提出",
    "举报",
    "投诉",
}
_NOTIFY = {"告知", "通知", "通报", "说明", "送达", "告诫"}
_ORDER = {"责令", "处罚", "吊销", "没收", "查处", "责成"}
# Extend only the verb heads used by the grammar. No unregistered role names.
_EXTRA = """
发出 保密 合并 办理 协助 安排 查阅 查询 拒绝 赔付 负担 缴费 加付 通报 说明 报送 报请
明确 保证 确保 设置 听取 遵守 处理 具备 遵循 接受 设立 组织 实施
要求 参与 签发 提出 延长 支持 隐瞒 配备 督促 作出 发布 开具
干涉 限制 侵害 损害 歧视 阻挠 招用 使用 拒付 收取 强迫 强令
扣留 收缴 拒不支付 责成 扣减 降低 提高 报送 指定 改正 解除
"""
_VERBS = set(labor_actions._ACTION).union(_EXTRA.split()) - {
    "负责机构",
    "不放假",
    "使用童工",
}
_HEAD = re.compile("|".join(sorted(_VERBS, key=lambda v: (-len(v), v))))
_ADVERB = re.compile(
    r"依法|及时|直接|按时|足额|如实|按月|每月|按期|定期|每年|一次性|先行|立即|共同|擅自|及时足额|继续|无故|随意|书面|事先|自行|分别|优先|一并|同时|严格|再次|按规定|逐月|主动|全额|及时地|积极|平等|共同|无偿|免费|逐级|统一|经常|按日|按年|按周|每周|实时"
    r"|(?:按照|依照|根据|依据|按)[^，]{0,32}?(?:有关规定|规定|标准|约定|要求|职责)"
    r"|(?:在|自|从)[^，]{0,26}?之日起[一二三四五六七八九十百\d]+(?:个?工作日|日|个?月|年)内"
    r"|提前[一二三四五六七八九十百\d]+(?:日|个?月|年)"
    r"|(?:在)?(?:试用|哺乳|医疗|服务|停工留薪)期(?:间|内|中)"
    r"|以[^，]{1,20}?为由|以[^，]{1,18}?形式"
)
_NOMINAL = re.compile(
    r"的|人|部门|机构|办法|管理|委员会|资格|单位|程序|制度|标准|期限|权|费用|费率"
)
_END = re.compile(r"(?:的|时|前|后|期间|情形之一|除外|为由|之日起|之日)$")
_PREMISE = re.compile(
    r"(?:的|时|后|前|无效|生效|届满|解除|终止|协商一致|未达成协议|不成|未履行|发生争议|发生劳动争议|发生事故|不能履行|未支付|未签订|有异议)$"
)
_PERIOD = re.compile(r"在?[^，]{1,15}?(?:期中|期内|期间)$")
_CITATION = re.compile(
    r"(?:本法|本条例|本规定|本办法|本解释|《[^》]+》)?第[零一二三四五六七八九十百\d]+[条款项](?:第[零一二三四五六七八九十百\d]+[款项])?(?:、第[零一二三四五六七八九十百\d]+项)?"
)
_PAYMENT = re.compile(r"工资|劳动报酬|加班费|工资报酬|薪金")
_SHARED = re.compile(
    r"(?:或者|或|和|、)(终止|解除|续订|变更|订立|履行|制止|维护|组织|干涉|限制|挪用|合并)"
)
_SHARED_HEADS = {
    "撤销",
    "解除",
    "终止",
    "订立",
    "履行",
    "变更",
    "续订",
    "预防",
    "遵守",
    "参加",
    "阻挠",
    "侵占",
}
# Split only specific coordinated predicates, never a conjunction followed by
# a verb-shaped noun ("安全生产教育和培训档案" is a single noun phrase).
_PARALLEL = {
    "延长": re.compile(r"(?:或者|或|和)(安排)(?=夜班)"),
    "提出": re.compile(r"(?:或者|或)(要求)(?=纠正)"),
    "投诉": re.compile(r"、(举报|申诉)"),
    "拒绝": re.compile(r"、(阻挠)"),
    "申请仲裁": re.compile(r"、(提起诉讼)"),
}
_FRONTED = re.compile(
    r"(?:费用|风险|工资|奖励|补贴|津贴|补偿金|赔偿金|补助金|工资报酬|劳动报酬)$"
)
_TIME_LIMIT = re.compile(r"在(?:每天的)?劳动时间内")
_STANDARD = re.compile(r"按照[^，]{1,26}标准(?=由)")


def _subject(text, actors, left, end):
    """Parse an adjacent and optionally coordinated actor group right-to-left."""
    end = _AUX.search(text, left, end).start()
    # 职工个人 and 职工本人 qualify the worker, not a second individual.
    full_end = end
    if text[left:end].endswith(("职工个人", "职工本人", "劳动者个人", "劳动者本人")):
        end -= 2
    group = []
    for a, b in reversed(actors):
        if a < left or b > end:
            continue
        if (not group and b != end) or (group and not _CONNECT.fullmatch(text, b, end)):
            break
        group.append((a, b if group else full_end))
        end = a
    return list(reversed(group))


def _role(mode, verb):
    if mode in {"义务", "责任分配"}:
        if verb in _PAY:
            return "支付义务人"
        if verb in _FEE:
            return "缴费义务人"
        if verb in _ORDER:
            return "执法主体"
        if verb == "承担":
            return "责任承担人"
    if mode in {"许可", "权利", "义务"} and verb in {"申请", "申请仲裁", "提起仲裁"}:
        return "申请人"
    return _ROLE[mode]


def _predicate(text, actors, start, stop):
    """Only skip transparent modifiers. Never promote a nested action to head."""
    pos = start
    side = []
    while pos < stop:
        match = _TIME_LIMIT.match(text, pos, stop) or _ADVERB.match(text, pos, stop)
        if match:
            pos = match.end()
            continue
        if text[pos] in "向为与对":
            receiver = next(
                ((a, b) for a, b in actors if a == pos + 1 and b <= stop), None
            )
            if receiver:
                side.append((text[pos], *receiver))
                pos = receiver[1]
                continue
        break
    verb = _HEAD.match(text, pos, stop)
    if not verb or _NOMINAL.match(text, verb.end(), stop):
        return None
    return verb, side


def _side_role(preposition, verb, obj):
    if preposition == "与":
        return "共同参与方"
    if verb in _PAY:
        return "报酬享有人" if _PAYMENT.search(obj) else "款项受领人"
    if verb in _NOTIFY:
        return "告知对象"
    if preposition == "向" and verb in _APPLY | {"办理"}:
        return "受理部门"
    return "受益人" if preposition == "为" else "受影响人"


def _object_role(verb):
    if verb in _PAY:
        return "给付对象"
    if verb in {"申请", "提起", "申报"}:
        return "申请事项"
    if verb in {"责令", "责成", "承担"}:
        return "法律后果"
    if verb in _ORDER:
        return "处分对象"
    return "行为对象"


def _scope(text, segments, n):
    """Walk back over contiguous guards only, never over other commands."""
    guards = []
    for part in reversed(segments[:n]):
        s = part[0]
        if (s.startswith("除") and s.endswith("外")) or s.endswith("除外"):
            role = "例外条件"
        elif s.startswith(("或者", "或")) and guards and guards[-1][0] == "前置条件":
            role = "前置条件"
        elif _PERIOD.fullmatch(s):
            role = "适用期间"
        elif s.startswith(("依照", "根据", "按照")) and s.endswith("规定"):
            role = "规范依据"
        elif (
            s.startswith(("对", "针对"))
            and any(
                s.endswith(word) for word in ("职工", "劳动者", "妇女", "人员", "工人")
            )
            or (
                _PREMISE.search(s)
                or s.startswith(("若", "如果", "如有", "违反"))
                or ("违反" in s and not _MODAL.search(s))
                or (guards and re.match(r"(?:自|从).+之日起.+内$", s))
                or (guards and re.search("违法(?:解除|终止)", s))
                or (
                    guards
                    and not _MODAL.search(s)
                    and (
                        "请求" in s
                        or "要求" in s
                        or s.startswith("或者")
                        or re.search(
                            r"(?:未|不)依法|当事人|不适应|不相适应|未提出|不申请|未参加|注册|拒绝|不同意|未按|规定|协商",
                            s,
                        )
                    )
                )
            )
        ):
            role = "前置条件"
        else:
            break
        guards.append((role, *part.span()))
    if n + 1 < len(segments):
        s = segments[n + 1]
        if s[0].endswith("除外"):
            guards.append(("例外条件", *s.span()))
    return guards


def _qualifiers(row, start, end):
    for dim, group, kind, a, b in row.hits:
        if a < start or end < b:
            continue
        if dim == "When":
            name = {
                "起算时间": "起算时间",
                "法定期限": "办理期限",
                "频次": "频次",
                "日期性质": "日期性质",
            }.get(group)
            if kind == "适用期间":
                name = "适用期间"
        elif dim == "How":
            name = {"办理方式": "办理方式", "实施方式": "办理方式"}.get(group)
            if kind == "比例下限":
                name = "比例下限"
        elif dim == "Why":
            name = {"规范依据": "规范依据", "致因事由": "事实原因"}.get(kind)
        elif dim == "Where":
            name = "发生地点" if group == "空间位置" else "办理地域"
        else:
            continue
        if name:
            yield name, a, b
    for m in re.finditer(r"以[^，]{1,18}?形式", row.text[start:end]):
        yield "办理方式", start + m.start(), start + m.end()
    for m in re.finditer(r"按时|按期|逐月", row.text[start:end]):
        yield "频次", start + m.start(), start + m.end()
    for m in re.finditer(r"(?:试用|哺乳|医疗|服务|停工留薪)期中", row.text[start:end]):
        yield "适用期间", start + m.start(), start + m.end()


_JOIN = re.compile(
    r"(?:并|但|但是|同时|还|也)(?:应当|必须|不得|可以|有权)|无需|无须|不必"
)
_SUBJECT_ROLES = set(_ROLE.values()) | {
    "支付义务人",
    "缴费义务人",
    "申请人",
    "执法主体",
    "裁判主体",
}


def _clause(row, actors, segments, n, previous):
    text = row.text
    seg = segments[n]
    left, right = seg.span()
    if (
        _END.search(seg[0])
        or _REJECT.search(seg[0])
        or re.search(r"的(?:条件|资格|标准|权利)由|的条件和标准|的资格条件", seg[0])
    ):
        return
    source = n
    cue = _MODAL.search(text, left, right)
    if cue:
        mode = cue.lastgroup
        subjects = _subject(text, actors, left, cue.start())
        if not subjects and previous and _JOIN.match(seg[0]):
            # Only within the current sentence, after a successfully parsed
            # peer command. Carry the subject and guards, not the old modal.
            subjects = [
                (s.start - row.start, s.end - row.start)
                for role, s in previous.args
                if role in _SUBJECT_ROLES
            ]
            while source > 0 and _JOIN.match(segments[source][0]):
                source -= 1
        head = cue.start() if cue[0] in {"享有", "享受"} else cue.end()
    elif seg[0].startswith("由") or _STANDARD.match(text, left, right):
        # "由 A 和 B 共同缴纳" is an allocation, not a carry-over of an
        # earlier actor or modality in the sentence.
        cue = re.compile("由").search(text, left, right)
        first = next(((a, b) for a, b in actors if a == cue.end()), None)
        if not first:
            return
        head = first[1]
        for a, b in actors:
            if a >= head and b <= right and _CONNECT.fullmatch(text, head, a):
                head = b
        subjects = _subject(text, actors, left + 1, head)
        mode = "责任分配"
    else:
        return
    if not subjects:
        return
    prefix = text[left : subjects[0][0]]
    if n == source and mode != "责任分配" and not _PRE_SUBJECT.fullmatch(prefix):
        return
    result = _predicate(text, actors, head, right)
    if result is None:
        return
    action, side = result
    verb = action[0]
    if mode == "责任分配" and verb not in _FEE | _PAY | _ORDER | {
        "承担",
        "负责",
        "办理",
        "负担",
        "处理",
        "执行",
        "核定",
        "认定",
        "制定",
    }:
        return
    # Coordinate object-sharing verbs, or split separate predicates. In
    # both cases the original operator and all guards bind to each action.
    bound = _SHARED.match(text, action.end(), right) if verb in _SHARED_HEADS else None
    pred = [(verb, action.start(), action.end())]
    if bound:
        pred = [
            (verb, action.start(), bound.end()),
            (bound[1], bound.start(1), bound.end()),
        ]
    elif verb in _PARALLEL:
        pred.extend(
            (m[1], m.start(1), m.end())
            for m in _PARALLEL[verb].finditer(text, action.end(), right)
        )
    for index, (word, at, a) in enumerate(pred):
        stop = right
        if not bound and index + 1 < len(pred):
            stop = pred[index + 1][1]
            stop -= 2 if text[:stop].endswith("或者") else 1
        yield from _make(
            row,
            actors,
            segments,
            n,
            source,
            subjects,
            mode,
            cue,
            word,
            at,
            side,
            a,
            stop,
        )


def _make(
    row, actors, segments, n, source, subjects, mode, cue, verb, at, side, a, stop
):
    text = row.text
    left = segments[n].start()
    if text.startswith("健全", a) and verb == "建立":
        a += 2
        if text.startswith("并落实", a):
            a += 3
    obj = text[a:stop]
    if obj.startswith(("或者", "以及", "和", "、", "并", "或")) or "下列" in obj:
        return
    args = []
    for x, y in subjects:
        role = _role(mode, verb)
        if (
            text[x:y] in {"人民法院", "仲裁庭", "仲裁委员会", "劳动争议仲裁委员会"}
            and verb in {"审理", "裁定", "判决", "裁决", "驳回", "支持", "受理", "认定"}
            and mode in {"许可", "义务"}
        ):
            role = "裁判主体"
        args.append((role, x, y))
    for prep, x, y in side:
        args.append((_side_role(prep, verb, obj), x, y))
    if mode == "责任分配":
        if cue.start() > left:
            args.append(("给付标准", left, cue.start()))
        if not obj and verb in {"支付", "负担", "承担", "清偿"} and n:
            prev = segments[n - 1]
            if _FRONTED.search(prev[0]) and not _MODAL.search(prev[0]):
                args.append(
                    ("给付对象" if verb == "支付" else "行为对象", *prev.span())
                )
    if obj and obj not in {"完毕", "到位", "完结", "完成"}:
        target = next(((x, y) for x, y in actors if x == a and y <= stop), None)
        if (
            target
            and (
                verb in _NOTIFY | _ORDER
                or (
                    mode == "禁止"
                    and verb
                    in {
                        "歧视",
                        "安排",
                        "强迫",
                        "要求",
                        "招用",
                        "强令",
                        "使用",
                        "延长",
                        "雇用",
                    }
                )
            )
            and not (verb in _NOTIFY and side)
            and not text.startswith("的", target[1])
            and not _CONNECT.match(text, target[1], stop)
        ):
            target_role = (
                "告知对象"
                if verb in _NOTIFY
                else ("保护对象" if mode == "禁止" else "受影响人")
            )
            args.append((target_role, *target))
            a = target[1]
        if a < stop:
            args.append((_object_role(verb), a, stop))
    if verb in _PAY:
        measure = re.compile(r"(?:按照|依照|按)[^，]{1,32}?标准").search(text, left, at)
        if measure:
            args.append(("给付标准", *measure.span()))
    for match in _TIME_LIMIT.finditer(text, left, at):
        args.append(("适用期间", *match.span()))
    for role, x, y in _scope(text, segments, source):
        args.append((role, x, y))
        if text[x:y].startswith(("对", "针对")):
            for start, end in actors:
                if start >= x and end == y:
                    args.append(
                        ("保护对象" if mode == "禁止" else "受益人", start, end)
                    )
        for citation in _CITATION.finditer(text, x, y):
            args.append(("涉及条款", *citation.span()))
    # Attach local procedure and timeframe to the head. Object text may
    # contain a different action (e.g. 告知其申请仲裁) or an agency title.
    limit = (
        at + len(verb)
        if verb
        in {
            "要求",
            "告知",
            "通知",
            "建议",
            "拒绝",
            "加强",
            "保证",
            "确保",
            "监督",
            "督促",
        }
        else stop
    )
    args.extend(_qualifiers(row, left, limit))
    yield draft(
        row,
        mode,
        ref(row, verb, at),
        [(role, ref(row, text[x:y], x)) for role, x, y in dict.fromkeys(args)],
        cue=ref(row, cue[0], cue.start()),
    )


def find(parts):
    for row in parts:
        if (
            row.parent is not None
            or _HEADER.match(row.text)
            or any(x in row.text for x in ("：", ":", "下列", "是指"))
        ):
            continue
        actors = [
            (a, b)
            for dim, group, _, a, b in row.hits
            if dim == "Who" and group == "主体提及"
        ]
        actors.extend(
            m.span(1)
            for m in re.finditer(
                r"[向为对](他人|举报人|投诉人|申请人)(?=提供|保密|告知|通知)", row.text
            )
            if m.span(1) not in actors
        )
        actors.sort()
        if not actors:
            continue
        segments = list(_CLAUSE.finditer(row.text))
        previous = None
        for n in range(len(segments)):
            candidates = tuple(_clause(row, actors, segments, n, previous))
            previous = candidates[-1] if candidates else None
            yield from candidates
