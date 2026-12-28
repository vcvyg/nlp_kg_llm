"""Domain paths are declared first. Never turn a legal role into a conversation fact."""

import re

from graphmind.taxonomy import Taxonomy

from .labor_locations import locate
from .labor_provisions import CATEGORIES, extract
from .labor_semantics import CATEGORIES as MINED_PATHS

# A participant's position belongs to an occurrence, not to a permanent person type.
ROLES = {
    "安排方": "事件主体",
    "执行人": "事件主体",
    "签约方": "事件主体",
    "交付方": "事件主体",
    "通知方": "事件主体",
    "拟申请人": "事件主体",
    "持有人": "事件主体",
    "员工": "事件主体",
    "职工": "事件主体",
    "接收方": "事件受体",
    "被安排人": "事件受体",
    "转达方": "涉及方",
    "抄送对象": "涉及方",
}
EVENTS = {
    "签订合同": "合同签订",
    "取得合同文本": "合同交付",
    "持有合同": "合同持有",
    "到岗通知": "工作通知",
    "工作": "工作经历",
    "离职": "工作经历",
    "入职": "工作经历",
    "加班": "工时变动",
    "加班日期性质": "排班认定",
    "补休安排": "补休状态",
    "工作时长": "工作经历",
    "连续工作满一年": "连续工龄",
    "累计工作年限": "累计工龄",
    "申请主体": "申请意向",
    "伤害类型": "伤害情形",
}
ACTIONS = {
    "到岗通知": ("沟通行为", r"通知|告诉|跟我说|对我说|让我|说"),
    "签订合同": ("签约行为", r"签订|签署|签字|签"),
    "取得合同文本": ("交付行为", r"拿到|领到|收到|交给|给了|发给|给"),
    "加班": ("工作行为", r"加班|延长工作时间|延时工作"),
    "申请主体": ("申请行为", r"申请|申报|报工伤|提交"),
    "工作": ("工作行为", "工作"),
    "离职": ("离职行为", "离职"),
    "入职": ("入职行为", "入职"),
}
SLOTS = {
    "occurred_at": ("When", "事件时间", "发生时间"),
    "effective_at": ("When", "事件时间", "涉及时间"),
    "lasted": ("When", "时间长度", "持续时长"),
    "located_at": ("Where", "空间位置", "事件发生地"),
    "stated_reason": ("Why", "陈述原因", "原话理由"),
    "via": ("How", "实施方式", "沟通或操作渠道"),
    "content": ("What", "陈述内容", "事件内容"),
}
LOCATIONS = {
    "document": "文件",
    "chapter": "章",
    "section": "节",
    "article": "条",
    "paragraph": "款",
    "item": "项",
    "subitem": "目",
    "annex": "附录",
    "locator": "完整定位",
    "url": "原文链接",
}
POSITIONS = {k: ("Where", "法条位置", v) for k, v in LOCATIONS.items()}
POSITIONS["version"] = ("When", "资料时间", "版本日期")
POSITIONS["span"] = ("Where", "文本位置", "规范正文字符区间")
CONDITIONS = {
    "signed": "签约状态",
    "received": "文本交付",
    "day_type": "排班性质",
    "compensatory": "补休条件",
    "continuous": "连续工作条件",
    "tenure": "累计工作条件",
    "applicant": "申请人条件",
    "injury_type": "伤害类型条件",
}
EXTRA = (
    ("What", "行为", "安排工作"),
    ("What", "行为对象", "合同文本"),
    ("What", "具体条款", "条文"),
    ("What", "具体条款", "分项正文"),
    ("What", "具体条款", "附录"),
    ("What", "具体条款", "引用原句"),
    ("What", "争议事项", "咨询议题"),
    ("What", "答复", "条件式答复"),
    ("What", "概念", "法律术语"),
    ("Who", "涉及方", "条文提及主体"),
    ("Where", "文本位置", "对话轮次与字符区间"),
    ("Why", "事件关联", "陈述因果"),
    ("When", "事件顺序", "先于"),
    ("Why", "引用依据", "直接依据"),
    ("How", "实施方式", "签署方式"),
    ("How", "实施方式", "通知渠道"),
    ("When", "日历属性", "加班日类型"),
)


class LaborTaxonomy(Taxonomy):
    def __init__(self):
        super().__init__(
            [
                *CATEGORIES,
                *MINED_PATHS,
                *SLOTS.values(),
                *POSITIONS.values(),
                *EXTRA,
                *(("Who", group, role) for role, group in ROLES.items()),
                *(("What", "事件", kind) for kind in EVENTS.values()),
                *(("What", "行为", kind) for kind, _ in ACTIONS.values()),
                *(("Why", "匹配条件", kind) for kind in CONDITIONS.values()),
            ]
        )

    def event(self, e):
        def item(path, value, target="", action=""):
            return self.bind(path, "event", e.id, value, target=target, action=action)

        yield item(("What", "事件", EVENTS[e.what]), e.what, e.id)
        yield item(
            ("Where", "文本位置", "对话轮次与字符区间"),
            f"第{e.turn}轮 [{e.source.start}, {e.source.end})",
        )
        for p in e.who:
            role = "执行人" if e.what == "加班" and p.role == "员工" else p.role
            action = (
                "安排工作" if role == "安排方" else ACTIONS.get(e.what, (e.what, ""))[0]
            )
            yield item(
                ("Who", ROLES[role], role), p.mention, "actor:" + p.entity, action
            )
        # The employee executes the work and can also be the recipient of an assignment.
        if e.what == "加班" and any(p.role == "安排方" for p in e.who):
            employee = next((p for p in e.who if p.role == "员工"), None)
            assignment = re.search(r"(?:要求|安排|让|通知)(?:了)?我", e.source.text)
            if employee and assignment:
                yield item(
                    ("Who", "事件受体", "被安排人"),
                    employee.mention,
                    "actor:" + employee.entity,
                    "安排工作",
                )
                yield item(
                    ("What", "行为", "安排工作"), assignment[0], action="安排工作"
                )
        if e.what in ACTIONS:
            kind, pattern = ACTIONS[e.what]
            if m := re.search(pattern, e.source.text):
                yield item(("What", "行为", kind), m[0], action=kind)
        if e.what in {"签订合同", "取得合同文本", "持有合同"} and (
            m := re.search(r"(?:书面)?(?:劳动)?合同(?:文本|副本)?", e.source.text)
        ):
            yield item(("What", "行为对象", "合同文本"), m[0])
        for edge, value in (
            ("occurred_at", e.when.occurred),
            ("effective_at", e.when.effective),
            ("lasted", e.when.duration),
            ("located_at", e.where),
            ("stated_reason", e.why),
            ("via", e.how),
            ("content", e.content),
        ):
            if not value:
                continue
            path = SLOTS[edge]
            if edge == "via" and e.what in {"签订合同", "到岗通知"}:
                path = (
                    "How",
                    "实施方式",
                    "签署方式" if e.what == "签订合同" else "通知渠道",
                )
            if edge == "content" and e.what == "加班日期性质":
                path = ("When", "日历属性", "加班日类型")
            yield item(path, value, e.id + ":" + edge)

    def connection(self, link):
        path = (
            ("When", "事件顺序", "先于")
            if link.predicate == "before"
            else ("Why", "事件关联", "陈述因果")
        )
        return self.bind(path, "event", link.left, link.source.text, target=link.right)

    def condition(self, subject, field, label, target, branch=""):
        return self.bind(
            ("Why", "匹配条件", CONDITIONS[field]),
            "rule" if branch else "event",
            subject,
            label,
            target=target,
            branch=branch,
        )

    def article(self, node, quote="", branch=""):
        def item(path, value):
            return self.bind(
                path,
                "article",
                node.id,
                value,
                branch=branch,
                locator=pos.get("locator", ""),
            )

        pos = locate(node, quote)
        yield item(
            ("What", "具体条款", "附录" if node.kind == "Annex" else "条文"), node.name
        )
        for key, path in POSITIONS.items():
            if key in pos:
                yield item(path, pos[key])
        if quote and "start" in pos and "end" in pos:
            yield item(POSITIONS["span"], f"[{pos['start']}, {pos['end']})")
            yield item(("What", "具体条款", "引用原句"), quote)
        for dimension, category, kind, value in extract(node, quote):
            if value not in node.description:
                raise ValueError("ungrounded provision detail")
            yield item((dimension, category, kind), value)

    def corpus(self, index):
        """Complete filing locations; generic mentions do not imply a legal duty."""
        for node in index.snapshot.nodes:
            if node.kind in ("Article", "Annex"):
                yield from self.article(node)
                if node.kind != "Article":
                    continue
                # Index unambiguous sublocations without choosing a branch for the user.
                # An enumerated paragraph may contain several items, so key by full path.
                for text in node.description.split():
                    position = locate(node, text)
                    if position.get("locator") == node.sources[0].locator:
                        continue
                    level = next(
                        (k for k in ("subitem", "item", "paragraph") if k in position),
                        None,
                    )
                    if level:
                        addr = position["locator"]
                        yield self.bind(
                            POSITIONS[level],
                            "corpus",
                            node.id,
                            position[level],
                            locator=addr,
                        )
                        yield self.bind(
                            ("What", "具体条款", "分项正文"),
                            "corpus",
                            node.id,
                            text,
                            locator=addr,
                        )
            elif node.kind == "Issue":
                yield self.bind(
                    ("What", "争议事项", "咨询议题"), "corpus", node.id, node.name
                )
        for edge in index.snapshot.edges:
            if edge.predicate == "MENTIONS":
                n = index.nodes[edge.right]
                path = (
                    ("Who", "涉及方", "条文提及主体")
                    if n.kind == "Actor"
                    else ("What", "概念", "法律术语")
                )
                yield self.bind(
                    path,
                    "corpus",
                    edge.left,
                    n.name,
                    target=n.id,
                    locator=index.nodes[edge.left].sources[0].locator,
                )

    def rule(self, uid, hypothesis, evidence, support, highlights, message):
        def item(path, value, target=""):
            return self.bind(path, "rule", uid, value, target=target, branch=uid)

        yield item(("What", "争议事项", "咨询议题"), hypothesis.topic)
        yield item(("What", "答复", "条件式答复"), message)
        quotes = dict(highlights)
        for node in evidence:
            if node.id in support:
                yield item(("Why", "引用依据", "直接依据"), node.name, node.id)
                yield from self.article(node, quotes.get(node.id, ""), uid)


TAXONOMY = LaborTaxonomy()
