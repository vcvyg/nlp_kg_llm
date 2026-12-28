"""Counterexamples for shared legal evidence, disjunction and branch boundaries."""

from collections import defaultdict
from dataclasses import replace

import pytest

from graphmind.domains import ENRICHERS, LOADERS, TAXONOMIES
from graphmind.domains.labor_special import find
from graphmind.enrichment import enrich
from graphmind.knowledge import build


@pytest.fixture(scope="module")
def articles():
    source = build(LOADERS["labor_rights"]())
    groups = defaultdict(list)
    for part in enrich(source, ENRICHERS[source.domain], TAXONOMIES[source.domain]):
        groups[part.node.name].append(part)
    return {name: tuple(rows) for name, rows in groups.items()}


def values(event, field):
    return [span.text for name, span in event.args if name == field]


def test_filing_permission_does_not_inherit_extension_or_mandatory_actor(articles):
    employer, fallback, late = find(articles["工伤保险条例第十七条"])
    assert late.mode == "责任分配" and values(late, "责任承担人") == ["用人单位"]
    assert not values(late, "申请人")
    assert employer.mode == "义务" and employer.cue.text == "应当"
    assert values(employer, "申请人") == ["所在单位"]
    assert values(employer, "办理期限") == ["30日内"]
    assert values(employer, "办理地域") == ["统筹地区"]
    assert values(employer, "例外条件") == ["遇有特殊情况"]
    assert values(employer, "延期程序") == ["经报社会保险行政部门同意"]
    assert values(employer, "延期结果") == ["申请时限可以适当延长"]
    assert fallback.mode == "许可" and fallback.cue.text == "可以"
    assert values(fallback, "申请人") == ["工伤职工", "近亲属", "工会组织"]
    assert values(fallback, "办理地域") == ["用人单位所在地统筹地区"]
    assert values(fallback, "办理期限") == ["1年内"]
    assert values(fallback, "前置条件") == ["用人单位未按前款规定提出工伤认定申请的"]
    assert values(fallback, "办理方式")[0].startswith("直接向")
    assert not values(fallback, "延期程序") and not values(fallback, "延期结果")
    assert employer.alternatives == ("起算时间",)
    assert fallback.alternatives == ("申请人", "起算时间")
    for event in (employer, fallback):
        assert event.action.text == "提出工伤认定申请"
        assert values(event, "受理部门") == ["社会保险行政部门"]
        assert values(event, "起算时间") == [
            "事故伤害发生之日",
            "被诊断、鉴定为职业病之日",
        ]
        assert event.action.start > event.cue.end
        assert (
            next(span.start for k, span in event.args if k == "申请事项")
            > event.action.start
        )


def test_wages_scoped_to_individual_items(articles):
    rows = articles["劳动法第四十四条"]
    events = list(find(rows))
    assert [e.row.parent for e in events] == [rows[0].start] * 3
    assert [values(e, "日期性质") for e in events] == [[], ["休息日"], ["法定休假日"]]
    assert "不能安排补休" in values(events[1], "前置条件")[0]
    for event, ratio in zip(events, ("一百五十", "二百", "三百"), strict=True):
        assert event.mode == "义务" and event.cue.start < event.row.start
        assert event.action.text == "支付" and event.action.start > event.row.start
        assert values(event, "给付对象") == ["工资报酬"]
        assert values(event, "比例下限") == [f"不低于工资的百分之{ratio}"]
        assert values(event, "计算基数") == ["工资"]
        assert [
            (key, span.text) for key, span in event.args if span.start < event.row.start
        ] == [("支付义务人", "用人单位"), ("报酬享有人", "劳动者")]
    # Item alone has no payer. A missing parent pointer must not select the first row.
    assert not list(find(rows[1:]))
    assert not list(find([rows[0], replace(rows[1], parent=None)]))


def test_tenure_bands_and_exclusions_are_distinct(articles):
    rows = articles["职工带薪年休假条例第三条"]
    short, middle, long = find(rows)
    for e, band, days in (
        (short, "已满1年不满10年", "5天"),
        (middle, "已满10年不满20年", "10天"),
        (long, "已满20年", "15天"),
    ):
        assert e.mode == "权利" and e.action.text == "年休假"
        assert values(e, "权利人") == ["职工"]
        assert values(e, "工龄区间") == [band]
        assert values(e, "休假天数") == [days]
    assert not list(find(rows[1:]))
    assert list(find([rows[0], rows[2]])) == [short]
    exclusions = list(find(articles["职工带薪年休假条例第四条"]))
    assert len(exclusions) == 5
    assert all(e.mode == "权利排除" and e.cue.text == "不" for e in exclusions)
    assert all("累计" in values(e, "前置条件")[0] for e in exclusions[1:])


def test_bidirectional_termination_and_limited_prohibition(articles):
    worker_events = list(find(articles["劳动合同法第三十八条"]))
    company_events = list(find(articles["劳动合同法第三十九条"]))
    restricted = list(find(articles["劳动合同法第四十二条"]))
    assert len(worker_events) == len(company_events) == len(restricted) == 6
    assert all(
        values(e, "行为实施人") == ["劳动者"] and e.mode == "许可"
        for e in worker_events
    )
    assert all(
        values(e, "行为实施人") == ["用人单位"] and e.mode == "许可"
        for e in company_events
    )
    assert all(
        values(e, "保护对象") == ["劳动者"] and e.mode == "禁止" for e in restricted
    )
    assert all(
        values(e, "限定依据") == ["依照本法第四十条、第四十一条的规定"]
        for e in restricted
    )
    assert all(
        e.action.text == "解除" and e.action.start < e.row.start for e in restricted
    )


def test_only_one_compensation_item_has_a_proviso(articles):
    items = list(find(articles["劳动合同法第四十六条"]))
    assert len(items) == 7
    assert [i for i, e in enumerate(items) if values(e, "例外条件")] == [4]
    assert values(items[4], "前置条件")[0].startswith("依照本法第四十四条第一项")
    assert "不同意续订" in values(items[4], "例外条件")[0]


def test_recognition_exclusion_is_not_a_ban_on_the_injured_worker(articles):
    included = list(find(articles["工伤保险条例第十四条"]))
    excluded = list(find(articles["工伤保险条例第十六条"]))
    assert len(included) == 7 and len(excluded) == 3
    assert all(e.mode == "认定" for e in included)
    assert all(
        e.mode == "认定排除" and not values(e, "禁止行为约束人") for e in excluded
    )
    assert values(excluded[0], "前置条件") == [
        "故意犯罪的",
        "符合本条例第十四条、第十五条的规定",
    ]


def test_changed_source_is_parsed_not_replayed(articles):
    # Vary the id, title and quantities while preserving the shape of the text.
    rows = articles["工伤保险条例第十七条"]
    doc = rows[0].node
    altered = replace(
        doc,
        name="另一份文件",
        id="other",
        description=doc.description.replace("30日内", "45日内").replace(
            "1年内", "2年内"
        ),
    )
    a, b, _ = find([replace(row, node=altered) for row in rows])
    assert values(a, "办理期限") == ["45日内"] and values(b, "办理期限") == ["2年内"]
    assert a.action.source == b.action.source == "other"
    assert all(
        altered.description[s.start : s.end] == s.text
        for e in (a, b)
        for _, s in e.args
    )
    # Do not promote a negative mention to an obligation.
    negative = replace(
        altered, description=altered.description.replace("应当自", "不得自")
    )
    assert not list(find([replace(rows[0], node=negative)]))


@pytest.mark.parametrize("title", ["失业保险条例第十四条", "社会保险法第四十五条"])
def test_all_requirements_belong_to_one_claim(title, articles):
    rows = articles[title]
    (event,) = find(rows)
    assert values(event, "权利人") == ["失业人员"]
    assert values(event, "给付对象") == ["失业保险金"]
    assert event.action.text == "领取"
    assert not event.alternatives
    conditions = values(event, "前置条件")
    assert len(conditions) == 3 and ("缴纳" in conditions[0] or "缴费" in conditions[0])
    assert "非因本人意愿" in conditions[1] and "失业登记" in conditions[2]
    if title.startswith("社会"):
        assert values(event, "资金来源") == ["失业保险基金"]
    # An excerpt with missing items must not silently weaken the conjunction.
    assert not list(find(rows[:3]))
    assert not list(find([rows[0], *rows[2:]]))


def test_required_materials_preserve_nested_choice(articles):
    (event,) = find(articles["工伤保险条例第十八条"])
    assert event.mode == "义务" and event.action.text == "提交"
    assert values(event, "申请事项") == ["工伤认定申请"]
    materials = values(event, "行为对象")
    assert len(materials) == 3 and "或者" in materials[-1] and not event.alternatives


def test_procedural_alternatives_do_not_replace_prerequisites(articles):
    contract = list(find(articles["劳动合同法第四十条"]))
    labor = list(find(articles["劳动法第二十六条"]))
    assert len(contract) == len(labor) == 3
    for e in contract:
        assert e.alternatives == ("办理方式",)
        assert len(values(e, "前置条件")) == 1
        notice, payment = values(e, "办理方式")
        assert "书面形式通知" in notice and "额外支付" in payment
    for e in labor:
        assert not e.alternatives
        assert values(e, "办理方式") == ["提前三十日以书面形式通知劳动者本人"]


def test_alternative_contracts_and_scoped_arbitration_appeal(articles):
    cases = list(find(articles["劳动合同法实施条例第十八条"]))
    assert len(cases) == 13
    assert all(
        e.alternatives == ("行为对象",) and len(values(e, "行为对象")) == 3
        for e in cases
    )
    assert all(
        values(e, "行为实施人") == ["劳动者"]
        and values(e, "共同参与方") == ["用人单位"]
        for e in cases
    )
    *appeals, claim = find(articles["劳动争议调解仲裁法第四十九条"])
    assert claim.action.text == "提起诉讼" and values(claim, "办理期限") == ["十五日内"]
    assert values(claim, "起算时间") == ["收到裁定书之日"]
    assert len(appeals) == 6
    for appeal in appeals:
        assert appeal.action.text == "申请撤销"
        assert values(appeal, "办理地域") == ["劳动争议仲裁委员会所在地"]
        assert values(appeal, "受理部门") == ["中级人民法院"]
        assert values(appeal, "办理期限") == ["三十日内"]
        assert len(values(appeal, "前置条件")) == 2


def test_notice_periods_are_local_to_the_correct_event(articles):
    general, probation = find(articles["劳动合同法第三十七条"])
    assert values(general, "办理期限") == ["提前三十日"]
    assert values(general, "办理方式") == ["书面形式"]
    assert not values(general, "适用期间")
    assert values(probation, "办理期限") == ["提前三日"]
    assert values(probation, "适用期间") == ["试用期内"]
    assert not values(probation, "办理方式")
