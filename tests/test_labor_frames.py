"""Grounded operator, argument, and scope regression cases."""

import pytest

from graphmind.domains import labor_frames, labor_semantics
from graphmind.enrichment import Fragment
from graphmind.knowledge import Node, Source


def frames(text):
    # Deliberately no article number or document identifier. The same
    # construction must survive changes to the actors, terms and source.
    node = Node(
        "sample", "规范", "Article", text, (), (), (Source("mirror", "1", "sample"),)
    )
    hits = tuple(sorted(labor_semantics.find(text), key=lambda h: (h[3], -h[4], h[:3])))
    part = Fragment(node, "sample", False, 0, len(text), "sample", None, hits, ())
    return list(labor_frames.find((part,)))


def args(frame):
    return {(key, span.text) for key, span in frame.args}


def test_repeat_mentions_conditions_and_payment():
    text = "劳动合同被确认无效，劳动者已付出劳动的，用人单位应当向劳动者支付劳动报酬"
    (payment,) = frames(text)
    assert payment.mode == "义务" and payment.cue.text == "应当"
    assert payment.action.text == "支付"
    assert args(payment) == {
        ("支付义务人", "用人单位"),
        ("报酬享有人", "劳动者"),
        ("给付对象", "劳动报酬"),
        ("前置条件", "劳动合同被确认无效"),
        ("前置条件", "劳动者已付出劳动的"),
    }
    assert dict(payment.args)["报酬享有人"].start == text.rindex("劳动者")


def test_exception_and_period_constrain_the_prohibition():
    text = "在试用期中，除劳动者有本法第三十九条和第四十条第一项、第二项规定的情形外，用人单位不得解除劳动合同"
    (event,) = frames(text)
    assert (event.mode, event.action.text, event.cue.text) == ("禁止", "解除", "不得")
    assert {
        ("适用期间", "在试用期中"),
        ("例外条件", text.split("，")[1]),
        ("禁止行为约束人", "用人单位"),
        ("涉及条款", "本法第三十九条"),
        ("行为对象", "劳动合同"),
    } <= args(event)
    assert "支付义务人" not in dict(event.args)


@pytest.mark.parametrize("insurance", ["工伤保险", "生育保险", "社会保险"])
def test_separate_modalities_and_identical_action_text(insurance):
    text = (
        f"职工应当参加{insurance}，由用人单位缴纳{insurance}费，职工不缴纳{insurance}费"
    )
    attend, pay, negated = frames(text)
    assert (attend.mode, pay.mode, negated.mode) == ("义务", "责任分配", "否定")
    assert ("义务承担人", "职工") in args(attend)
    assert ("缴费义务人", "用人单位") in args(pay)
    assert ("否定主体", "职工") in args(negated)
    assert pay.action.text == negated.action.text == "缴纳"
    assert pay.action.start < negated.action.start
    assert "缴费义务人" not in dict(negated.args)
    (personal,) = frames(f"职工个人不缴纳{insurance}费")
    assert ("否定主体", "职工个人") in args(personal)


@pytest.mark.parametrize(
    "text",
    [
        "用人单位不得不解除劳动合同",
        "劳动者不能不支付赔偿金",
        "用人单位不得再不缴纳社会保险费",
        "用人单位可以不支付工资",
        "用人单位未按规定缴纳工伤保险费的",
        "失业人员应当缴纳的基本医疗保险费从失业保险基金中支付",
        "职工享受社会保险待遇的条件和标准由法律、法规规定",
        "用人单位不得安排下列劳动：",
        "（三）用人单位不得解除劳动合同的",
        "劳动者要求用人单位支付工资的",
        "劳动者向用人单位主张用人单位应当支付工资",
        "用人单位与劳动者约定无需缴纳社会保险费的",
    ],
)
def test_no_decontextualized_duty(text):
    assert frames(text) == []


def test_shared_heads_parallel_predicates_and_opposite_modals():
    a, b, c = frames(
        "对怀孕7个月以上的女职工，用人单位不得延长劳动时间或者安排夜班劳动，并应当在劳动时间内安排一定的休息时间"
    )
    assert (a.mode, a.action.text) == ("禁止", "延长")
    assert (b.mode, b.action.text) == ("禁止", "安排")
    assert (c.mode, c.action.text) == ("义务", "安排")
    assert ("保护对象", "女职工") in args(a) & args(b)
    assert ("行为对象", "劳动时间") in args(a)
    assert ("行为对象", "夜班劳动") in args(b)
    assert ("受益人", "女职工") in args(c)
    assert ("适用期间", "在劳动时间内") in args(c)
    assert ("前置条件", "对怀孕7个月以上的女职工") in args(a) & args(b) & args(c)
    end, terminate = frames("用人单位不得解除或者终止劳动合同")
    assert (end.action.text, terminate.action.text) == ("解除", "终止")
    assert ("行为对象", "劳动合同") in args(end) & args(terminate)


def test_preserve_compound_objects_and_negative_decisions():
    (keep,) = frames("生产经营单位应当建立安全生产教育和培训档案")
    assert ("行为对象", "安全生产教育和培训档案") in args(keep)
    (deny,) = frames("劳动者请求支付经济补偿的，人民法院不予支持")
    assert deny.mode == "否定处理" and ("裁判主体", "人民法院") in args(deny)
    (order,) = frames("用人单位未缴费的，由劳动行政部门责令限期改正")
    assert ("法律后果", "限期改正") in args(order)
    assert ("执法主体", "劳动行政部门") in args(order)


def test_subject_can_persist_but_modality_cannot():
    notice, exempt, paid = frames(
        "用人单位应当书面通知劳动者终止劳动关系，无需向劳动者支付经济补偿，但是应当依法向劳动者支付其实际工作时间的劳动报酬"
    )
    assert notice.action.text == "通知"
    assert (exempt.mode, paid.mode) == ("义务豁免", "义务")
    assert ("否定主体", "用人单位") in args(exempt)
    assert ("给付对象", "经济补偿") in args(exempt)
    assert ("报酬享有人", "劳动者") in args(paid)
    assert ("支付义务人", "用人单位") in args(paid)


def test_time_clock_and_payment_standard():
    (event,) = frames("社会保险经办机构应当自收到申请之日起10个工作日内办理完毕")
    assert {("起算时间", "自收到申请之日起"), ("办理期限", "10个工作日内")} <= args(
        event
    )
    assert ("行为对象", "完毕") not in args(event)
    (payment,) = frames(
        "用人单位应当按照劳动者提供正常劳动时的工资标准向劳动者支付上述期间的工资"
    )
    assert ("给付标准", "按照劳动者提供正常劳动时的工资标准") in args(payment)
    assert ("给付对象", "上述期间的工资") in args(payment)
