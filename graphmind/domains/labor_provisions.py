"""Clause-scoped annotations of reviewed legal text, never assertions about the user."""

from dataclasses import asdict

from graphmind.knowledge import Node, digest

# Register the hierarchy before matching an instance. Each terminal names a role
# relative to the provision, not a permanent attribute of a person.
_PATHS = {
    "payer": ("Who", "事件主体", "支付义务人"),
    "worker": ("Who", "事件受体", "报酬享有人"),
    "party": ("Who", "事件主体", "合同持有人"),
    "leave": ("Who", "事件受体", "休假权利人"),
    "guarantor": ("Who", "事件主体", "保障义务人"),
    "applicant": ("Who", "事件主体", "法定申请主体"),
    "affected": ("Who", "事件受体", "伤害涉及职工"),
    "relative": ("Who", "涉及方", "亲属"),
    "office": ("Who", "涉及方", "受理部门"),
    "employer": ("Who", "涉及方", "未依规定申请的单位"),
    "act": ("What", "行为", "法定行为"),
    "object": ("What", "行为对象", "合同文本"),
    "pay": ("What", "行为对象", "报酬"),
    "right": ("What", "权利义务", "法定权利"),
    "duty": ("What", "权利义务", "法定义务"),
    "event": ("What", "事件", "申请事由"),
    "exception": ("What", "权利义务", "例外后果"),
    "start": ("When", "起算时间", "法定起点"),
    "deadline": ("When", "法定期限", "申请时限"),
    "sign": ("When", "法定期限", "订立时限"),
    "date": ("When", "日期性质", "工作日类别"),
    "period": ("When", "工作时长", "连续工作"),
    "band": ("When", "工作时长", "累计工龄区间"),
    "jurisdiction": ("Where", "办理地域", "受理范围"),
    "if": ("Why", "适用条件", "前置条件"),
    "except": ("Why", "例外条件", "排除事由"),
    "extend": ("Why", "例外条件", "延长条件"),
    "rate": ("How", "计算标准", "工资比例"),
    "limit": ("How", "计算标准", "比例下限"),
    "days": ("How", "计算标准", "年休假天数"),
    "formula": ("How", "计算标准", "期间扣除"),
    "form": ("How", "办理方式", "订立形式"),
    "copies": ("How", "办理方式", "持有份数"),
    "file": ("How", "办理方式", "申请路径"),
    "approval": ("How", "办理方式", "延期程序"),
}
CATEGORIES = tuple(_PATHS.values())

# Pin title + normalized body + all source metadata. A corpus revision must not
# silently inherit the old paragraph or item numbering.
_PINS = {
    "contract:10": "62332e60a863e8c25db65ebd2dd07564b837b459b34ebb1bd4e12e425c45224b",
    "contract:16": "09fa02cf937f561b77cbaacdc48ba3481b46dc4446e4ae41b56ea14a3877fe6e",
    "labor:44": "af43bf31a7244f9b30ddb9fce1d37b5b3d79892a57aa4a28170620300b6cae2d",
    "leave:2": "9750e16fe320803671d1f972c41d1a144758a341764bce8826f06313262bd760",
    "leave:3": "5195ac386b46ae6e2b2bcf3e258cf43a3fb0d7a36941a0e9d2d39f5ff3eef54c",
    "leave:4": "f37a5420c7f39e66ddcd9c41de7fcbe376e14aded87d33161e784a40d0400627",
    "injury:17": "8be6cfb3c5ef44006f3398cb298adf1da3b22fe1d07cbb8b261a0d92c0d8a350",
    "spc3:7": "9aca03b525513aaf3752be051eccf625c66004d68d6c96c0815346a687f939e0",
}


def _segments(key, body):
    """Yield scoped text, shared lead-in and (category, literal) annotations."""
    parts = body.split(" ")
    if key == "contract:10":
        yield (
            parts[1],
            "",
            [
                ("if", "已建立劳动关系，未同时订立书面劳动合同"),
                ("act", "订立书面劳动合同"),
                ("object", "书面劳动合同"),
                ("form", "书面"),
                ("start", "用工之日"),
                ("sign", "一个月内"),
                ("duty", "应当自用工之日起一个月内订立书面劳动合同"),
            ],
        )
    elif key == "contract:16":
        yield (
            parts[1],
            "",
            [
                ("party", "用人单位"),
                ("party", "劳动者"),
                ("object", "劳动合同文本"),
                ("act", "各执一份"),
                ("copies", "各执一份"),
            ],
        )
    elif key == "labor:44":
        for item in parts[1:]:
            condition, payment = item[3:].split("，")
            ratio = payment.split("工资的")[1].split("的工资报酬")[0]
            values = [
                ("payer", "用人单位"),
                ("worker", "劳动者"),
                ("pay", "工资报酬"),
                ("duty", "应当按照下列标准支付高于劳动者正常工作时间工资的工资报酬"),
                ("act", "支付"),
                ("if", condition.removesuffix("的")),
                ("rate", ratio),
                ("limit", "不低于"),
            ]
            values.extend(
                ("date", day) for day in ("休息日", "法定休假日") if day in item
            )
            yield item, parts[0], values
    elif key == "leave:2":
        yield (
            parts[0],
            "",
            [
                ("guarantor", "单位"),
                ("leave", "职工"),
                ("period", "连续工作1年以上"),
                ("right", "享受带薪年休假"),
                ("duty", "单位应当保证职工享受年休假"),
            ],
        )
    elif key == "leave:3":
        for band in parts[0].split("；"):
            interval, days = band.rstrip("。").split("，年休假")
            yield (
                band,
                "职工累计工作",
                [
                    ("leave", "职工"),
                    ("band", interval.removeprefix("职工累计工作")),
                    ("days", days),
                ],
            )
    elif key == "leave:4":
        for item in parts[1:]:
            yield (
                item,
                parts[0],
                [
                    ("leave", "职工"),
                    ("except", item[3:].rstrip("；。")),
                    ("exception", "不享受当年的年休假"),
                ],
            )
    elif key == "injury:17":
        common = [
            ("office", "社会保险行政部门"),
            ("act", "提出工伤认定申请"),
            ("start", "事故伤害发生之日"),
            ("start", "被诊断、鉴定为职业病之日"),
        ]
        yield (
            parts[0],
            "",
            common
            + [
                ("applicant", "所在单位"),
                ("affected", "职工"),
                ("event", "事故伤害"),
                ("event", "职业病"),
                ("deadline", "30日内"),
                ("jurisdiction", "统筹地区"),
                ("extend", "遇有特殊情况"),
                ("approval", "经报社会保险行政部门同意"),
                ("exception", "申请时限可以适当延长"),
            ],
        )
        yield (
            parts[1],
            "",
            common
            + [
                ("applicant", "工伤职工"),
                ("applicant", "近亲属"),
                ("applicant", "工会组织"),
                ("employer", "用人单位"),
                ("if", "用人单位未按前款规定提出工伤认定申请"),
                ("deadline", "1年内"),
                ("jurisdiction", "用人单位所在地统筹地区"),
                (
                    "file",
                    "直接向用人单位所在地统筹地区社会保险行政部门提出工伤认定申请",
                ),
            ],
        )
    elif key == "spc3:7":
        yield (
            parts[0],
            "",
            [
                ("affected", "职工"),
                ("relative", "近亲属"),
                ("except", "不属于职工或者其近亲属自身原因超过工伤认定申请期限"),
                ("formula", "被耽误的时间不计算在工伤认定申请期限内"),
            ],
        )


def reviewed_key(node: Node) -> str:
    """A matching source contains reviewed passages, never necessarily all of them."""
    props = dict(node.properties)
    key = f"{props.get('document_id')}:{props.get('number')}"
    if node.kind != "Article" or key not in _PINS:
        return ""
    body = node.description
    if digest([node.name, body, [asdict(s) for s in node.sources]]) != _PINS[key]:
        return ""
    return key


def extract(node: Node, quote: str = "") -> list[tuple[str, str, str, str]]:
    """Use a single reviewed segment. Whole-text auxiliaries are opt-in."""
    key = reviewed_key(node)
    if not key:
        return []
    body = node.description
    if quote:
        if not quote.strip() or body.count(quote) != 1:
            return []
    elif key not in {"leave:2", "leave:4"}:
        # No implicit winner across disjoint rates, filing windows or bands.
        return []
    paths = []
    for part, lead, values in _segments(key, body):
        if quote and quote not in part:
            continue
        for category, value in values:
            if (
                not value
                or (value not in part and value not in lead)
                or value not in body
            ):
                raise ValueError("ungrounded provision annotation")
            paths.append((*_PATHS[category], value))
    return list(dict.fromkeys(paths))
