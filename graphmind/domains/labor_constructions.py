"""Construction rules with no compulsory actor, e.g. definitions and fine schedules."""

import re

from graphmind.ontology import draft, ref

from .labor_actors import _NAME

# Every group names a syntactic dependency. Keep complete ranges and conjunctions.
_CONSTRUCTIONS = (
    (
        "禁止",
        (
            rf"(?P<禁止行为约束人>{_NAME})(?P<前置条件>招用人员时?|招聘人员时?|录用人员时?|招用劳动者时?)，"
            r"(?P<cue>不得|不准)(?P<act>歧视|排斥|拒绝录用)(?P<保护对象>残疾人|妇女|劳动者|求职者)"
        ),
    ),
    (
        "义务",
        (
            rf"(?P<前置条件>[^，]+(?:情形|情形的|情况的))，"
            rf"(?P<choices>(?:{_NAME}|待遇享受人员)(?:(?:、|或者)其?(?:{_NAME}|待遇享受人员))*)"
            rf"(?P<cue>应当|必须)自(?P<起算时间>[^，]+之日)起(?P<办理期限>[0-9一二三四五六七八九十百]+(?:个工作日|日|个月)内)(?P<act>告知|通知)(?P<告知对象>{_NAME})"
        ),
    ),
    (
        "定义",
        (
            r"(?:[（(][一二三四五六七八九十]+[）)])?(?:本(?:条例|法|条|规定)所称|前款规定的)?"
            r"(?P<术语>[^，：:。]{1,28})，?(?P<act>是指)(?P<释义>.+)"
        ),
    ),
    (
        "施行",
        r"(?P<规范文件>本(?:条例|法|规定|解释|办法))自(?P<生效时间>(?:\d+年\d+月\d+日|(?:发布|公布)之日))起(?P<act>施行)",
    ),
    (
        "适用",
        r"(?P<适用范围>[^：:]+)，(?P<act>适用)(?P<规范文件>本(?:条例|法|规定|办法))",
    ),
    (
        "制定",
        r"(?P<制定目的>为了?.+?)，(?:(?P<规范依据>(?:根据|依据|依照).+?)，)?(?P<act>制定)(?P<规范文件>本(?:条例|法|规定|办法))",
    ),
    (
        "义务",
        r"(?P<行为对象>[^，]{1,12}(?:台账|档案|记录|资料|凭证))(?P<cue>应当|必须)(?P<act>保存)(?P<适用期间>[一二三四五六七八九十百\d]+年(?:以上|以内)?)",
    ),
    (
        "义务",
        r"(?P<适用范围>[^，]+的假日)，(?P<前置条件>如果[^，]+)，(?P<cue>应当)在(?P<日期性质>工作日|休息日)(?P<act>补假)",
    ),
    (
        "许可",
        r"(?P<前置条件>在[^，]+前支付[^，]+)，并(?P<附加条件>依法承担[^，]+责任的)，(?P<cue>可以)(?P<act>从轻处罚|减轻或者免除刑事处罚)",
    ),
    (
        "禁止",
        (
            rf"(?P<cue>禁止|严禁)(?:(?P<actors>{_NAME}(?:或者{_NAME})*))?"
            r"(?P<适用期间>在就业中)?(?:为(?P<受保护人>[^，]+?未成年人))?"
            r"(?P<act>招用|使用|歧视|安排|介绍|雇用|强迫)(?P<保护对象>(?:未满[^，]+周岁的)?(?:未成年人|童工|女职工|未成年工|残疾人|妇女))?(?P<行为对象>就业|从事.+)?"
        ),
    ),
    (
        "处罚",
        (
            r"(?P<前置条件>[^，：:]{2,35}的)，(?:(?P<法律后果>没收违法所得)，)?"
            r"(?P<act>并处|处以|处)(?P<处罚标准>[零一二三四五六七八九十百千万\d]+元(?:以上)?(?:[零一二三四五六七八九十百千万\d]+元)?以下)的(?P<行为对象>罚款)"
        ),
    ),
)
_PATTERNS = tuple((mode, re.compile(expr)) for mode, expr in _CONSTRUCTIONS)


def find(parts):
    for row in parts:
        for mode, pattern in _PATTERNS:
            m = pattern.fullmatch(row.text)
            if not m:
                continue
            args = []
            for name, literal in m.groupdict().items():
                if not literal or name in {"act", "cue"}:
                    continue
                if name == "choices":
                    args.extend(
                        ("义务承担人", ref(row, a[0], m.start(name) + a.start()))
                        for a in re.finditer("待遇享受人员|" + _NAME, literal)
                    )
                    continue
                if name == "actors":
                    args.extend(
                        (
                            "禁止行为约束人",
                            ref(row, actor[0], m.start(name) + actor.start()),
                        )
                        for actor in re.finditer(_NAME, literal)
                    )
                    continue
                role = {"受保护人": "保护对象", "附加条件": "前置条件"}.get(name, name)
                args.append((role, ref(row, literal, m.start(name))))
            if not args:
                continue
            action = ref(row, m["act"], m.start("act"))
            cue = (
                ref(row, m["cue"], m.start("cue"))
                if m.groupdict().get("cue")
                else action
            )
            alternatives = ()
            if "或者" in m.groupdict().get("choices", ""):
                alternatives = ("义务承担人",)
            if "或者" in (m.groupdict().get("actors") or ""):
                alternatives = ("禁止行为约束人",)
            yield draft(row, mode, action, args, cue=cue, alternatives=alternatives)
            break
