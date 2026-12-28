"""Labor event, entity and relation schemas. Roles never identify an entity."""

import re

from graphmind.ontology import Ontology, Predicate

from .labor_actions import _ACTION, _OBJECT
from .labor_actors import _IDENTITIES

MODES = (
    "义务",
    "禁止",
    "权利",
    "许可",
    "责任分配",
    "否定",
    "义务豁免",
    "否定处理",
    "肯定处理",
    "权利排除",
    "认定",
    "认定排除",
    "适用",
    "定义",
    "施行",
    "制定",
    "处罚",
)

# The same person or organization can play any compatible role on another event.
_ACTORS = {
    "自然人": "劳动人员 派遣劳动人员 重点保护群体 工伤与职业病人员 就业与退休人员 亲属及监护人 负责人及管理人员 办案和执法人员",
    "组织机构": "用工组织 派遣组织 工程参与方 企事业组织 仲裁调解组织 司法机关 政府机关 劳动与社保主管部门 卫生与安全监管部门 其他行政部门 社保与公积金机构 医疗与鉴定机构 就业与培训机构 社会及基层组织",
    "主体集合": "争议当事方 工会与职工代表 参保缴费方 代理及证人 一般主体 未细分主体",
}
_IDENTITIES_BY_TYPE = {
    label: ("Who", kind, label)
    for kind, labels in _ACTORS.items()
    for label in labels.split()
}
_IDENTITIES_BY_TYPE["工会组织"] = ("Who", "组织机构", "工会组织")
_WHOS = tuple(_IDENTITIES_BY_TYPE.values())
_HEADS = {
    **_OBJECT,
    "台账": "材料与记录",
    "资料": "材料与记录",
    "档案": "材料与记录",
    "材料": "材料与记录",
    "名册": "材料与记录",
    "合同": "合同与协议",
    "协议": "合同与协议",
    "施工担保": "工程用工",
    "工程款支付担保": "工程用工",
    "劳动时间": "工时与休假",
    "夜班劳动": "工时与休假",
    "补假": "工时与休假",
    "权利": "权利义务",
    "义务": "权利义务",
    "责任": "监督与责任",
    "行政许可决定": "监督与责任",
    "手续": "办理程序",
    "登记": "办理程序",
    "诉讼请求": "争议解决",
    "终结执行": "争议解决",
    "裁决": "争议解决",
    "作业": "安全生产",
    "保密": "合同约束",
    "费用": "费用",
    "处罚": "监督与责任",
    "工伤": "工伤与伤残待遇",
    "就业": "就业与市场",
    "信用记录": "材料与记录",
}
_ENDINGS = tuple(sorted(_HEADS, key=len, reverse=True))
_THINGS = tuple(
    ("What", "事项", name)
    for name in sorted({*_HEADS.values(), "复合事项", "其他事项"})
)
_SPECIAL_ACTIONS = {
    **{
        k: "监督与追责"
        for k in [
            "并处",
            "处",
            "从轻处罚",
            "减轻或者免除刑事处罚",
            "督促",
            "限制",
            "责成",
            "拒付",
            "拒不支付",
        ]
    },
    **{k: "规范内容" for k in ["是指", "适用", "认定为", "视同"]},
    **{
        k: "权益保障"
        for k in [
            "要求",
            "保证",
            "确保",
            "遵守",
            "具备",
            "遵循",
            "组织",
            "设立",
            "设置",
            "接受",
            "使用",
            "拒绝",
            "协助",
            "参与",
            "配备",
            "维护",
            "歧视",
            "侵害",
            "干涉",
            "阻挠",
            "强迫",
            "强令",
            "损害",
        ]
    },
    **{k: "登记与办理" for k in ["查询", "提出", "处理", "指定", "作出", "查阅"]},
    **{
        k: "告知与交付"
        for k in [
            "报告",
            "通报",
            "发出",
            "发布",
            "说明",
            "报送",
            "报请",
            "明确",
            "听取",
            "送达",
            "隐瞒",
            "开具",
        ]
    },
    **{
        k: "支付与给付"
        for k in ["赔付", "加付", "负担", "收取", "扣减", "降低", "提高", "缴费"]
    },
    **{k: "劳动用工" for k in ["安排", "延长", "介绍", "雇用"]},
    "申请撤销": "协商与救济",
    "合并": "组织变动",
    "保密": "信息管理",
    "提出工伤认定申请": "登记与办理",
    "年休假": "劳动用工",
    "享受年休假": "劳动用工",
    "享受": "权益保障",
    "认定为工伤": "登记与办理",
    "视同工伤": "登记与办理",
    "不予支持": "审理与裁判",
    "予以支持": "审理与裁判",
}
_ACTION_TYPES = tuple(
    sorted({*_ACTION.values(), *_SPECIAL_ACTIONS.values(), "其他行为"})
)
_ROLES = {
    "事件主体": "义务承担人 禁止行为约束人 权利人 行为实施人 责任承担人 支付义务人 缴费义务人 申请人 执法主体 裁判主体 否定主体",
    "事件受体": "受益人 款项受领人 报酬享有人 保护对象 告知对象 受影响人",
    "涉及方": "受理部门 监管部门 代理人 证明人 共同参与方",
}
_OBJECTS = ("行为对象", "给付对象", "申请事项", "处分对象", "资金来源")
# The key is a relation. A target belongs to a separate type hierarchy.
_VALUES = {
    "限定依据": ("Why", "适用条件", "所限条文"),
    "术语": ("What", "概念", "定义术语"),
    "释义": ("What", "概念", "法定含义"),
    "适用范围": ("What", "规范内容", "适用范围"),
    "规范文件": ("What", "具体条款", "法规指称"),
    "生效时间": ("When", "规范效力", "施行时点"),
    "制定目的": ("Why", "规范目的", "立法目的"),
    "责令内容": ("What", "规范结果", "责令事项"),
    "涉及条款": ("What", "具体条款", "引用条文"),
    "法律后果": ("What", "规范结果", "责任或处分"),
    "延期结果": ("What", "规范结果", "期限变更"),
    "前置条件": ("Why", "适用条件", "事实前提"),
    "例外条件": ("Why", "例外条件", "排除事由"),
    "事实原因": ("Why", "原因", "事实原因"),
    "规范依据": ("Why", "依据", "规范依据"),
    "适用期间": ("When", "时间范围", "适用期间"),
    "起算时间": ("When", "时间起点", "触发时点"),
    "办理期限": ("When", "法定期限", "期限区间"),
    "日期性质": ("When", "日历属性", "日期类别"),
    "工龄区间": ("When", "时间长度", "累计工龄"),
    "频次": ("When", "时间约束", "周期或时序"),
    "办理地域": ("Where", "空间位置", "管辖或受理地域"),
    "发生地点": ("Where", "空间位置", "事发场所"),
    "办理方式": ("How", "实施方式", "程序或渠道"),
    "延期程序": ("How", "实施方式", "延期审批"),
    "给付标准": ("How", "计量标准", "给付数额"),
    "比例下限": ("How", "计量标准", "最低比例"),
    "计算基数": ("How", "计量标准", "基准量"),
    "休假天数": ("How", "计量标准", "法定天数"),
    "处罚标准": ("How", "计量标准", "处罚幅度"),
}
_RESTRICT = {
    "申请人": ("许可", "权利", "义务"),
    "禁止行为约束人": ("禁止",),
    "报酬享有人": ("权利", "义务", "责任分配"),
    "执法主体": ("责任分配", "义务", "许可"),
    "裁判主体": ("肯定处理", "否定处理", "义务", "许可", "认定", "认定排除"),
    "支付义务人": ("义务", "责任分配"),
    "缴费义务人": ("义务", "责任分配"),
    "义务承担人": ("义务", "责任分配"),
    "否定主体": ("否定", "义务豁免", "权利排除"),
    "权利人": ("权利", "许可"),
}
_ACTION_LIMITS = {
    "支付义务人": (
        "支付",
        "给付",
        "发放",
        "先行支付",
        "补发",
        "赔付",
        "垫付",
        "清偿",
        "补偿",
        "赔偿",
        "退还",
        "加付",
    ),
    "缴费义务人": ("缴纳", "缴存", "缴费", "补缴", "代扣代缴", "代缴"),
    "休假天数": ("年休假", "享受年休假", "享受", "休假"),
}
_RANGES = {
    "受理部门": (
        "仲裁调解组织",
        "司法机关",
        "劳动与社保主管部门",
        "卫生与安全监管部门",
        "政府机关",
        "其他行政部门",
        "医疗与鉴定机构",
        "社保与公积金机构",
    ),
    "裁判主体": ("仲裁调解组织", "司法机关"),
    "监管部门": (
        "政府机关",
        "其他行政部门",
        "劳动与社保主管部门",
        "卫生与安全监管部门",
    ),
    "执法主体": (
        "政府机关",
        "其他行政部门",
        "劳动与社保主管部门",
        "卫生与安全监管部门",
        "社保与公积金机构",
        "办案和执法人员",
    ),
    "报酬享有人": (
        "劳动人员",
        "派遣劳动人员",
        "重点保护群体",
        "工伤与职业病人员",
        "就业与退休人员",
        "一般主体",
    ),
}


def _targets(role):
    if role in _RANGES:
        return tuple(_IDENTITIES_BY_TYPE[t] for t in _RANGES[role])
    return _WHOS


PREDICATES = {
    **{
        role: Predicate(
            ("Who", group, role),
            _targets(role),
            _RESTRICT.get(role, ()),
            _ACTION_LIMITS.get(role, ()),
        )
        for group, roles in _ROLES.items()
        for role in roles.split()
    },
    **{key: Predicate(("What", "事件客体", key), _THINGS) for key in _OBJECTS},
    **{
        key: Predicate(
            (*path[:2], key),
            (path,),
            actions=_ACTION_LIMITS.get(key, ()),
            local=key in {"涉及条款", "规范文件", "限定依据", "规范依据", "生效时间"},
        )
        for key, path in _VALUES.items()
    },
}


def classify(predicate, text):
    if predicate in _VALUES:
        return _VALUES[predicate]
    if predicate in _OBJECTS:
        label = _HEADS.get(text)
        if not label:
            if re.search(r"或者|、|以及|和", text):
                label = "复合事项"
            else:
                label = next(
                    (_HEADS[k] for k in _ENDINGS if text.endswith(k)), "其他事项"
                )
        return ("What", "事项", label)
    # Never turn a lone action or a non-participant into a person by the slot name.
    if text in _ACTION or text in _OBJECT and text not in _IDENTITIES:
        raise ValueError(f"not a participant: {text}")
    key = _IDENTITIES.get(text, "未细分主体")
    if text.endswith(("未成年人", "女职工", "残疾人")):
        key = "重点保护群体"
    if text.endswith("人民法院"):
        key = "司法机关"
    if text in {"举报人", "投诉人", "他人"}:
        key = "一般主体"
    if text == "待遇享受人员":
        key = "参保缴费方"
    if text in {"职工个人", "劳动者本人", "职工本人", "劳动者个人"}:
        key = "劳动人员"
    if text in {
        "工会组织",
        "工会",
        "工会委员会",
        "基层工会",
        "基层工会委员会",
        "上级工会",
    }:
        key = "工会组织"
    return _IDENTITIES_BY_TYPE[key]


def _kind(action):
    return _SPECIAL_ACTIONS.get(action, _ACTION.get(action, "其他行为"))


def find(parts):
    from . import labor_constructions, labor_frames, labor_special

    specialized = (*labor_special.find(parts), *labor_constructions.find(parts))
    handled = {item.row.id for item in specialized}
    yield from specialized
    for item in labor_frames.find(parts):
        if item.row.id not in handled:
            yield item


ONTOLOGY = Ontology(
    "labor_rights",
    MODES,
    (
        *_WHOS,
        *_THINGS,
        *_VALUES.values(),
        *(("What", "行为", k) for k in _ACTION_TYPES),
        *(("What", "事件", k) for k in _ACTION_TYPES),
        ("Where", "法条位置", "原文定位"),
        ("What", "具体条款", "规范句段"),
    ),
    PREDICATES,
    find,
    classify,
    lambda action: ("What", "行为", _kind(action)),
    lambda action: ("What", "事件", _kind(action)),
)
