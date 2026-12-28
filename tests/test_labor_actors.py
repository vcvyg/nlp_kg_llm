"""The same actor may be mentioned, addressed, or obliged in different clauses."""

import pytest

from graphmind.domains.labor_actors import CATEGORIES, find


def roles(sentence):
    rows = list(find(sentence))
    assert len(rows) == len(set(rows))
    assert all(
        row[:3] in CATEGORIES and 0 <= row[3] < row[4] <= len(sentence) for row in rows
    )
    return {
        (category, kind, sentence[start:end])
        for _, category, kind, start, end in rows
        if category != "主体提及"
    }


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "用人单位应当向劳动者支付劳动报酬",
            {
                ("事件主体", "支付义务人", "用人单位"),
                ("事件受体", "报酬享有人", "劳动者"),
            },
        ),
        (
            "单位应当保证职工享受年休假",
            {("事件主体", "保障义务人", "单位"), ("事件受体", "休假权利人", "职工")},
        ),
        (
            "当事人一方也可以直接向劳动争议仲裁委员会申请仲裁",
            {
                ("事件主体", "法定申请主体", "当事人一方"),
                ("涉及方", "受理部门", "劳动争议仲裁委员会"),
            },
        ),
        (
            "劳动行政部门应当责令用人单位支付",
            {
                ("事件主体", "行政执法主体", "劳动行政部门"),
                ("事件受体", "责令对象", "用人单位"),
            },
        ),
        (
            "用人单位不得安排劳动者进入存在高毒物品的设备、容器或者狭窄封闭场所作业",
            {
                ("事件主体", "禁止行为约束主体", "用人单位"),
                ("事件受体", "保护对象", "劳动者"),
            },
        ),
        (
            "其遗属可以领取丧葬补助金和抚恤金",
            {("事件受体", "待遇享有人", "遗属"), ("涉及方", "亲属", "遗属")},
        ),
        (
            "用人单位应当按时缴纳工伤保险费",
            {("事件主体", "缴费义务人", "用人单位")},
        ),
        (
            "劳动者可以依法向当地人民法院申请支付令，人民法院应当依法发出支付令",
            {
                ("事件主体", "法定申请主体", "劳动者"),
                ("涉及方", "受理部门", "人民法院"),
                ("事件主体", "法定义务主体", "人民法院"),
            },
        ),
    ],
)
def test_predicates_bind_roles_to_exact_mentions(sentence, expected):
    assert roles(sentence) == expected


def test_preserve_identity_and_positions_separately_from_roles():
    sentence = "（二）被派遣劳动者、劳务派遣单位和用工单位"
    rows = list(find(sentence))
    assert [
        (kind, sentence[i:j])
        for _, category, kind, i, j in rows
        if category == "主体提及"
    ] == [
        ("派遣劳动人员", "被派遣劳动者"),
        ("派遣组织", "劳务派遣单位"),
        ("用工组织", "用工单位"),
    ]
    assert not roles(sentence)
    assert len(CATEGORIES) == len(set(CATEGORIES))


@pytest.mark.parametrize(
    "sentence",
    [
        "劳动者请求用人单位支付经济补偿的",
        "用人单位未按前款规定提出工伤认定申请的",
        "单位的工作人员，依法应当承担责任",
        "向用人单位所在地统筹地区社会保险行政部门提出工伤认定申请",
        "用人单位未向劳动者支付工资",
    ],
)
def test_no_obligor_inferred_from_mention_or_claim(sentence):
    assert all(category != "事件主体" for category, _, _ in roles(sentence))


def test_statute_titles_and_nonactor_homographs():
    assert not list(find("依据《中华人民共和国工会法》规定，单位时间内的个人所得税"))


def test_work_location_is_not_the_filing_office():
    sentence = "向用人单位所在地统筹地区社会保险行政部门提出工伤认定申请"
    assert roles(sentence) == {("涉及方", "受理部门", "社会保险行政部门")}


def test_earned_wage_is_not_a_duty_marker():
    assert not roles("月工资按照劳动者应得工资计算")
