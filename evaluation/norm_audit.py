"""Hand-selected relation checks over the 29 pinned labor documents.

Run with python -S -m evaluation.norm_audit. These checks deliberately include
hard cases and the public examples. They measure satisfaction of the listed
assertions only, not accuracy, recall, or applicability to an individual case.
Failures are shared during development, so the cases are regression checks,
not an unseen benchmark.
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    article: str
    prefix: str
    mode: str
    action: str
    required: tuple[tuple[str, str], ...]
    # Any one of these in an event with this action is a counterexample,
    # even when the same clause also contains a perfect-looking prediction.
    forbidden: tuple[tuple[str, str], ...] = ()


# Use the literal source form unless prefixed with ~ for a substring. Only
# explicit alternatives separated by | can substitute for a predicate/mode.
def matches(expected, actual):
    return any(
        choice[1:] in actual if choice.startswith("~") else choice == actual
        for choice in expected.split("|")
    )


def has(event, pair):
    predicate, value = pair
    if predicate == "mode":
        return matches(value, event.mode)
    return any(
        matches(predicate, r.predicate) and matches(value, r.value)
        for r in event.relations
    )


def assess(probe, events):
    """All requirements must hold on *one* event. No across-event joins."""
    candidates = [e for e in events if matches(probe.action, e.action)]
    expected = (("mode", probe.mode), *probe.required)
    missing = min(
        ([p for p in expected if not has(e, p)] for e in candidates),
        key=len,
        default=list(expected),
    )
    conflicts = [p for p in probe.forbidden if any(has(e, p) for e in candidates)]
    if conflicts:
        status = "conflict"
    elif not candidates:
        status = "missing_action"
    elif missing:
        status = "incomplete"
    else:
        status = "matched"
    return {"status": status, "missing": missing, "conflicts": conflicts}


def audit(rows, events, probes):
    """Resolve manually chosen passages independently of event content."""
    sources = defaultdict(list)
    for row in rows:
        p = dict(row.node.properties)
        sources[f"{p['document_id']}:{p.get('number')}"].append(row)
    by_clause = defaultdict(list)
    for e in events:
        by_clause[e.source, e.start, e.end].append(e)
    checks = []
    for probe in probes:
        parts = [r for r in sources[probe.article] if r.text.startswith(probe.prefix)]
        if len(parts) != 1:
            raise ValueError(
                f"ambiguous or missing evidence: {probe.article} {probe.prefix}"
            )
        r = parts[0]
        group = by_clause[r.node.id, r.start, r.end]
        result = assess(probe, group)
        checks.append(
            {
                "source": probe.article,
                "locator": r.locator,
                "start": r.start,
                "text": r.text,
                "expected": [probe.mode, probe.action],
                **result,
                "observed": [
                    [
                        e.mode,
                        e.action,
                        [(rel.predicate, rel.value) for rel in e.relations],
                    ]
                    for e in group
                ]
                if result["status"] != "matched"
                else [],
            }
        )
    return {
        "documents": len({p.article.split(":")[0] for p in probes}),
        "checks": len(checks),
        "outcomes": dict(Counter(c["status"] for c in checks)),
        "cases": checks,
    }


# Each priority case checks a role or constraint lost by the old
# subject-action-object graph. Data is independent of extraction dictionaries.
DUTY = "义务承担人"
BLOCKED = "禁止行为约束人"
OBJ = "行为对象"
PAID = "给付对象|行为对象"
COND = "前置条件"
PRIORITY = (
    Probe(
        "contract:28",
        "劳动合同被确认无效",
        "义务",
        "支付",
        (
            ("支付义务人", "用人单位"),
            ("报酬享有人|款项受领人", "劳动者"),
            (PAID, "劳动报酬"),
            (COND, "~劳动合同被确认无效"),
            (COND, "~劳动者已付出劳动"),
        ),
        (("支付义务人", "劳动者"), ("报酬享有人|款项受领人", "用人单位")),
    ),
    Probe(
        "contract:21",
        "在试用期中",
        "禁止",
        "解除",
        (
            (BLOCKED, "用人单位"),
            (OBJ, "劳动合同"),
            ("适用期间|前置条件", "~试用期"),
            ("例外条件", "~第三十九条和第四十条第一项、第二项"),
        ),
        (("mode", "许可|义务|权利"),),
    ),
    Probe(
        "injury:10",
        "用人单位应当按时",
        "义务",
        "缴纳",
        (
            ("缴费义务人", "用人单位"),
            (PAID, "工伤保险费"),
        ),
        (("缴费义务人", "职工个人"),),
    ),
    Probe(
        "injury:10",
        "职工个人不缴纳",
        "否定|义务豁免",
        "缴纳",
        (
            ("否定主体|受益人", "职工个人"),
            (PAID, "工伤保险费"),
        ),
        (("mode", "义务|禁止"),),
    ),
    Probe(
        "insurance:33",
        "职工应当参加",
        "义务",
        "参加",
        ((DUTY, "职工"), (OBJ, "工伤保险")),
    ),
    Probe(
        "insurance:33",
        "职工应当参加",
        "责任分配|义务",
        "缴纳",
        (
            ("缴费义务人|责任承担人", "用人单位"),
            (PAID, "工伤保险费"),
        ),
        (("缴费义务人|责任承担人|义务承担人", "职工"),),
    ),
    Probe(
        "insurance:33",
        "职工应当参加",
        "否定|义务豁免",
        "缴纳",
        (
            ("否定主体|受益人", "职工"),
            (PAID, "工伤保险费"),
        ),
        (("否定主体", "用人单位"),),
    ),
    Probe(
        "injury:17",
        "职工发生事故伤害",
        "义务",
        "提出工伤认定申请",
        (
            ("申请人", "所在单位"),
            ("申请事项", "工伤认定申请"),
            ("受理部门", "社会保险行政部门"),
            ("办理期限", "30日内"),
            ("起算时间", "~事故伤害发生之日"),
            ("起算时间", "~鉴定为职业病之日"),
        ),
        (("办理期限", "1年内"), ("申请人", "近亲属|工会组织")),
    ),
    Probe(
        "injury:17",
        "用人单位未按前款规定提出",
        "许可",
        "提出工伤认定申请",
        (
            ("申请人", "工伤职工"),
            ("申请人", "近亲属"),
            ("申请人", "工会组织"),
            ("申请事项", "工伤认定申请"),
            ("受理部门", "社会保险行政部门"),
            ("办理地域", "~用人单位所在地"),
            ("办理期限", "1年内"),
            ("起算时间", "~事故伤害发生之日"),
            ("起算时间", "~鉴定为职业病之日"),
            (COND, "~用人单位未按前款规定提出工伤认定申请"),
        ),
        (("办理期限", "30日内"), ("申请人", "用人单位|社会保险行政部门")),
    ),
    *(
        Probe(
            "labor:44",
            prefix,
            "义务",
            "支付",
            (
                ("支付义务人", "用人单位"),
                ("报酬享有人", "劳动者"),
                ("给付对象", "工资报酬"),
                (COND, "~" + condition),
                ("比例下限", "不低于工资的百分之" + rate),
            ),
            tuple(
                ("比例下限", "~百分之" + other)
                for other in ("一百五十", "二百", "三百")
                if other != rate
            ),
        )
        for prefix, condition, rate in [
            ("（一）", "延长工作时间", "一百五十"),
            ("（二）", "休息日安排劳动者工作又不能安排补休", "二百"),
            ("（三）", "法定休假日", "三百"),
        ]
    ),
    *(
        Probe(
            "leave:3",
            prefix,
            "权利",
            "年休假",
            (
                ("权利人", "职工"),
                ("工龄区间", "~" + band),
                ("休假天数", days),
            ),
            tuple(
                ("休假天数", other)
                for other in ("5天", "10天", "15天")
                if other != days
            ),
        )
        for prefix, band, days in [
            ("职工累计工作", "已满1年不满10年", "5天"),
            ("已满10年", "已满10年不满20年", "10天"),
            ("已满20年", "已满20年", "15天"),
        ]
    ),
)

# Additional checks are scored even if unsupported. A missing event with an
# implicit actor is safer than an invented subject but still a missing event.
BREADTH = (
    Probe(
        "arb:16",
        "人民法院应当",
        "义务",
        "发出",
        (("裁判主体|义务承担人", "人民法院"), (OBJ, "支付令")),
    ),
    Probe(
        "child:2",
        "禁止任何单位或者个人",
        "禁止",
        "介绍",
        ((BLOCKED, "~单位"), ("保护对象", "~未成年人"), (OBJ, "就业")),
    ),
    Probe(
        "disability:4",
        "禁止在就业中",
        "禁止",
        "歧视",
        (("保护对象", "残疾人"),),
        ((BLOCKED, "残疾人"),),
    ),
    Probe(
        "fee:4",
        "缴费单位、缴费个人",
        "义务",
        "缴纳",
        (("缴费义务人", "缴费单位"), ("缴费义务人", "缴费个人"), (PAID, "社会保险费")),
    ),
    Probe(
        "holidays:6",
        "全体公民放假",
        "义务",
        "补假",
        ((COND, "~如果适逢周六、周日"), ("日期性质|适用期间", "~工作日")),
    ),
    Probe(
        "hours:6",
        "任何单位和个人",
        "禁止",
        "延长",
        ((BLOCKED, "~单位"), (OBJ, "~工作时间")),
    ),
    Probe(
        "housing:28",
        "住房公积金管理中心不得",
        "禁止",
        "提供",
        ((BLOCKED, "住房公积金管理中心"), (OBJ, "担保")),
    ),
    Probe(
        "hr:33",
        "服务台账应当保存",
        "义务",
        "保存",
        ((OBJ, "服务台账"), ("办理期限|适用期间", "2年以上")),
        ((DUTY, "服务台账"),),
    ),
    Probe(
        "implementation:30",
        "劳务派遣单位不得",
        "禁止",
        "招用",
        (
            (BLOCKED, "劳务派遣单位"),
            ("保护对象|受影响人", "被派遣劳动者"),
            ("办理方式", "~非全日制用工"),
        ),
    ),
    Probe(
        "inspection:9",
        "劳动保障行政部门应当",
        "义务",
        "保密",
        ((DUTY, "劳动保障行政部门"), ("保护对象|受益人", "举报人")),
    ),
    Probe(
        "job:29",
        "用人单位招用人员",
        "禁止",
        "歧视",
        ((BLOCKED, "用人单位"), ("保护对象", "残疾人"), (COND, "~招用人员")),
    ),
    Probe(
        "maternity:9",
        "对哺乳未满",
        "禁止",
        "延长",
        ((BLOCKED, "用人单位"), ("保护对象", "~女职工"), (OBJ, "劳动时间")),
    ),
    Probe(
        "occupation:4",
        "劳动者依法享有",
        "权利",
        "享有",
        (("权利人", "劳动者"), (OBJ, "~职业卫生保护")),
    ),
    Probe(
        "pension:25",
        "个人出现国家规定",
        "义务",
        "告知",
        (
            (DUTY, "用人单位"),
            ("告知对象", "社会保险经办机构"),
            ("办理期限", "20个工作日内"),
            ("起算时间", "~相关情形发生之日"),
        ),
    ),
    Probe(
        "relief:36",
        "用人单位应当建立",
        "义务",
        "建立",
        ((DUTY, "用人单位"), (OBJ, "职业健康监护档案")),
    ),
    Probe(
        "safety:51",
        "生产经营单位必须",
        "义务",
        "参加",
        ((DUTY, "生产经营单位"), (OBJ, "工伤保险")),
    ),
    Probe(
        "spc1:25",
        "仲裁裁决被撤销的",
        "义务",
        "裁定",
        (
            ("裁判主体", "人民法院"),
            (COND, "~仲裁裁决被撤销"),
            ("法律后果|行为对象", "终结执行"),
        ),
    ),
    Probe(
        "spc2:18",
        "用人单位违法解除",
        "义务",
        "支付",
        (
            ("支付义务人", "用人单位"),
            ("报酬享有人|款项受领人", "劳动者"),
            (PAID, "~工资"),
            ("给付标准|计算基数", "~正常劳动时的工资标准"),
        ),
    ),
    Probe(
        "spc3:9",
        "社会保险行政部门无过错的",
        "许可",
        "驳回",
        (
            ("裁判主体", "人民法院"),
            (COND, "~社会保险行政部门无过错"),
            (OBJ, "~诉讼请求"),
        ),
    ),
    Probe(
        "spc4:6",
        "在一审宣判前",
        "许可",
        "从轻处罚|处罚",
        ((COND, "~一审宣判前"), (COND, "~承担相应赔偿责任")),
    ),
    Probe(
        "unemployment:14",
        "具备下列条件",
        "许可",
        "领取",
        (
            ("行为实施人|权利人|受益人", "失业人员"),
            (PAID, "失业保险金"),
            (COND, "~履行缴费义务满1年"),
            (COND, "~非因本人意愿中断就业"),
            (COND, "~已办理失业登记，并有求职要求"),
        ),
    ),
    Probe(
        "union:13",
        "任何组织和个人",
        "禁止",
        "合并",
        ((BLOCKED, "~组织"), (OBJ, "工会组织")),
    ),
    Probe(
        "wages:24",
        "建设单位应当向施工单位",
        "义务",
        "提供",
        ((DUTY, "建设单位"), ("受益人|受影响人", "施工单位"), (OBJ, "工程款支付担保")),
        ((DUTY, "施工单位"),),
    ),
    Probe(
        "women:58", "妇女享有", "权利", "享有", (("权利人", "妇女"), (OBJ, "~继承权"))
    ),
)
PROBES = PRIORITY + BREADTH


def evaluate():
    from graphmind.domains import ENRICHERS, LOADERS, TAXONOMIES
    from graphmind.domains.labor_ontology import ONTOLOGY
    from graphmind.enrichment import enrich
    from graphmind.knowledge import build
    from graphmind.ontology import model

    domain = "labor_rights"
    snapshot = build(LOADERS[domain]())
    rows = tuple(enrich(snapshot, ENRICHERS[domain], TAXONOMIES[domain]))
    events = tuple(model(rows, ONTOLOGY))
    report = audit(rows, events, PROBES)
    report["snapshot"] = snapshot.version
    report["priority"] = dict(
        Counter(c["status"] for c in report["cases"][: len(PRIORITY)])
    )
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
