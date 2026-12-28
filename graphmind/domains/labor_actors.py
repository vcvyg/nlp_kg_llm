"""Labor actors: lexical identities and independently evidenced roles per clause."""

import re
from collections.abc import Iterator

# Prefer the whole identity (e.g. 被派遣劳动者 rather than 劳动者). These matches
# alone imply neither an obligation nor a finding about an individual case.
_GROUPS = {
    "用工组织": "用人单位 用工单位 原用人单位 所在单位 生产经营单位 雇主 个体经济组织",
    "派遣组织": "劳务派遣单位 劳务派遣企业",
    "工程参与方": "建设单位 施工单位 施工总承包单位 分包单位 总承包单位 承包单位 工程监理单位 承包人 发包人 包工头",
    "企事业组织": "企业 事业单位 事业组织 企业事业单位 企业事业组织 民办非企业单位 个体工商户 合伙企业 个人独资企业 国有企业 外商投资企业",
    "劳动人员": "劳动者 职工 工人 雇工 员工 从业人员 工作人员 非全日制从业人员 灵活就业人员 自谋职业人员",
    "派遣劳动人员": "被派遣劳动者 被派遣职工",
    "重点保护群体": "女职工 女工 妇女 未成年工 未成年人 童工 儿童 残疾人 农民工 进城务工人员",
    "工伤与职业病人员": "工伤职工 工亡职工 伤残职工 患病职工 职业病病人 疑似职业病病人 受到事故伤害的职工",
    "就业与退休人员": "失业人员 失业职工 失业者 求职者 求职人员 就业困难人员 高校毕业生 退休人员 退休职工 离退休人员",
    "亲属及监护人": "供养亲属 近亲属 亲属 家属 遗属 父母 监护人 配偶 子女 继承人",
    "工会与职工代表": "工会 工会组织 工会委员会 基层工会 基层工会委员会 上级工会 职工代表 职工代表大会 工会主席 工会会员 工会工作人员",
    "负责人及管理人员": "主要负责人 负责人 法定代表人 主管人员 责任人员 直接责任人员 责任人 管理人员 管理人 安全生产管理人员 实际控制人",
    "争议当事方": "当事人 双方当事人 当事人一方 申请人 被申请人 第三人 被告 原告 申诉人",
    "代理及证人": "代理人 法定代理人 委托代理人 诉讼代理人 律师 证人 鉴定人",
    "仲裁调解组织": "劳动争议仲裁委员会 劳动人事争议仲裁委员会 仲裁委员会 劳动争议仲裁机构 仲裁机构 仲裁庭 劳动争议调解委员会 企业劳动争议调解委员会 调解委员会 调解组织 人民调解组织",
    "司法机关": "人民法院 人民检察院 检察机关",
    "办案和执法人员": "仲裁员 调解员 审判人员 劳动保障监察员 监察员 职业卫生监督执法人员 执法人员",
    "政府机关": "人民政府 国务院 国家机关 公安机关 监察机关 审计机关 税务机关 主管机关",
    "劳动与社保主管部门": "劳动行政部门 劳动保障行政部门 劳动和社会保障行政部门 人力资源社会保障行政部门 人力资源和社会保障行政部门 人力资源社会保障部门 社会保险行政部门 医疗保障行政部门 劳动保障部门",
    "卫生与安全监管部门": "卫生行政部门 卫生健康主管部门 疾病预防控制部门 安全生产监督管理部门 应急管理部门 负有安全生产监督管理职责的部门 职业卫生监督管理部门",
    "其他行政部门": "财政部门 民政部门 住房城乡建设主管部门 教育行政部门 工商行政管理部门 市场监督管理部门 有关部门 主管部门 行政部门",
    "社保与公积金机构": "社会保险经办机构 经办机构 社会保险费征收机构 社会保险服务机构 社会保险监督委员会 住房公积金管理中心 住房公积金管理委员会 受委托银行",
    "参保缴费方": "参保人员 参保人 参保单位 缴费单位 缴费个人",
    "医疗与鉴定机构": "医疗机构 医疗卫生机构 医疗保险定点医疗机构 工伤康复机构 康复机构 辅助器具配置机构 鉴定机构 劳动能力鉴定委员会 职业病诊断鉴定委员会 职业卫生技术服务机构",
    "就业与培训机构": "职业中介机构 人力资源服务机构 经营性人力资源服务机构 公共人力资源服务机构 公共就业服务机构 职业技能培训机构 职业培训机构",
    "社会及基层组织": "社会团体 社会组织 居民委员会 村民委员会 基层群众性自治组织 妇女联合会 残疾人联合会 农村集体经济组织",
    "一般主体": "任何单位 任何组织 任何个人 任何人 个人 单位 本单位 公民 自然人 法人",
}

_IDENTITIES = {
    word: group for group, words in _GROUPS.items() for word in words.split()
}
_NAME = "(?:" + "|".join(sorted(_IDENTITIES, key=len, reverse=True)) + ")"
_NAMES = re.compile(r"《[^》]*》|" + _NAME)
_ROLES = {
    "事件主体": (
        "法定义务主体",
        "禁止行为约束主体",
        "权利行使主体",
        "法定申请主体",
        "支付义务人",
        "缴费义务人",
        "保障义务人",
        "行政执法主体",
        "裁判主体",
    ),
    "事件受体": (
        "报酬享有人",
        "款项受领人",
        "待遇享有人",
        "休假权利人",
        "保护对象",
        "告知对象",
        "责令对象",
    ),
    "涉及方": ("受理部门", "亲属"),
}
CATEGORIES = tuple(
    ("Who", category, kind)
    for category, kinds in {"主体提及": _GROUPS, **_ROLES}.items()
    for kind in kinds
)
_ROLE_CATEGORY = {
    role: category for category, roles in _ROLES.items() for role in roles
}
_AGENCIES = {"政府机关", "劳动与社保主管部门", "卫生与安全监管部门", "其他行政部门"}
_TRIBUNALS = {"司法机关", "仲裁调解组织"}
_OFFICES = _AGENCIES | _TRIBUNALS | {"社保与公积金机构", "医疗与鉴定机构"}
_DUTY = r"(?:应当|必须|应(?!聘|急|用|诉|邀|得))"
_MAY = r"(?:也?可以|有权)"
_MODIFIER = r"(?:依法|及时|直接|按时|足额|按月|每月|按期|一次性|先行)*"
_TO = rf"向{_NAME}{_MODIFIER}"
# The filing office can be qualified by jurisdiction. A unit mentioned in
# the address (用人单位所在地) must not become the receiving office.
_DESTINATION = re.compile(
    r"向(?:当地的?|本单位|统筹地区|有管辖权的|设区的市级|省、自治区、直辖市|"
    r"原|上一级|所在单位|中级|国务院|县级以上人民政府|"
    r"[^，：向]{0,20}所在地(?:统筹地区|地方人民政府|的?(?:中级|基层)?)?)?$"
)
_FILING = re.compile(r"(?:提出.{0,10}?申请|申请(?!人)|申报|提交|报送|投诉|举报)")
_APPLICATION = re.compile(
    rf"(?:{_DUTY}|{_MAY}){_MODIFIER}(?:向[^，：]{{2,35}}?)?(?:提出[^，：]{{0,10}}?申请|申请(?!人))"
)
_PAYMENT = re.compile(
    rf"(?:(?:按照|依照|按)[^，：]{{1,32}}?规定)?{_MODIFIER}(?:{_TO})?(?:支付|给付|赔付)(?!的)"
)


def _role(before: str, group: str, after: str) -> str | None:
    """Require a local predicate or explicit argument marker. Never inherit a subject."""
    if group in _OFFICES and _FILING.match(after) and _DESTINATION.search(before):
        return "受理部门"
    if before.endswith("向"):
        if re.match(rf"{_MODIFIER}(?:支付|给付|发放|补发)", after):
            if re.match(
                rf"{_MODIFIER}(?:支付|发放|补发)(?:正常|两倍的|加班|劳动|本人的|当月的|基本)*(?:工资|报酬)",
                after,
            ):
                return "报酬享有人"
            return "款项受领人"
        if after.startswith(("说明", "告知", "通知", "通报")):
            return "告知对象"
        return None
    if before.endswith(("责令", "责成")):
        return "责令对象"
    if before.endswith(("告知", "通知", "书面告知")) and not after.startswith("的"):
        return "告知对象"
    if before.endswith(
        (
            "不得安排",
            "禁止安排",
            "不得招用",
            "不得使用",
            "不得歧视",
            "不得强迫",
            "不得强令",
        )
    ):
        return "保护对象"
    if re.match(
        r"(?:可以|依法|有权|生育)?享(?:受|有)(?:带薪|年休假|产假|婚假|休假|寒暑假)",
        after,
    ):
        return "休假权利人"
    if before.endswith(
        (
            "对",
            "给",
            "与",
            "为",
            "将",
            "请",
            "要求",
            "督促",
            "保证",
            "保障",
            "保护",
            "帮助",
        )
    ):
        return None
    if group in _OFFICES and re.match(
        rf"(?:{_DUTY}|{_MAY})?(?:依法|予)?受理(?!的)", after
    ):
        return "受理部门"
    if group in _AGENCIES and re.match(
        rf"(?:{_DUTY}|{_MAY})?(?:依法)?(?:责令|处罚|查处|监督检查|予以处罚|处以|给予警告)",
        after,
    ):
        return "行政执法主体"
    if group in _TRIBUNALS and re.match(
        rf"(?:{_DUTY}|{_MAY})?(?:依法)?(?:判决|裁决|裁定|审理|应予支持|不予支持)", after
    ):
        return "裁判主体"
    if after.startswith(("不得", "严禁", "不准", "禁止")):
        return "禁止行为约束主体"
    if _APPLICATION.match(after):
        return "法定申请主体"
    # "应当缴纳的费用从基金中支付" modifies the fee. The payer can differ.
    if re.match(rf"{_DUTY}{_MODIFIER}(?:缴纳|支付|给付|承担|缴存)的", after):
        return None
    duty = re.match(_DUTY, after)
    if (duty and _PAYMENT.match(after[duty.end() :])) or (
        before.endswith("由") and _PAYMENT.match(after)
    ):
        return "支付义务人"
    if re.match(rf"{_DUTY}{_MODIFIER}(?:缴纳|缴存|缴费|补缴)", after):
        return "缴费义务人"
    if re.match(rf"{_DUTY}(?:依法)?(?:保障|保证|保护|维护)", after):
        return "保障义务人"
    if duty:
        return "法定义务主体"
    if re.match(r"(?:可以|依法|有权)?(?:享受|领取)(?!的)", after):
        return "待遇享有人"
    if after.startswith(("享有", "有权", "可以")):
        return "权利行使主体"
    return None


def find(text: str) -> Iterator[tuple[str, str, str, int, int]]:
    """Yield exact, half-open offsets into this sentence; roles may share a mention."""
    for match in _NAMES.finditer(text):
        start, end = match.span()
        word = match.group()
        if word.startswith("《"):
            continue
        before = text[max(0, start - 32) : start]
        after = text[end : end + 80].split("，", 1)[0]
        if word == "单位" and after.startswith(("时间", "面积", "长度", "数量")):
            continue
        if word == "个人" and after.startswith(
            ("所得税", "账户", "信息", "隐私", "财产", "权益")
        ):
            continue
        if word == "被告" and after.startswith("知"):
            continue
        if word == "法人" and before.endswith(("违", "执")):
            continue
        if word in {"工会", "企业", "妇女"} and after.startswith("法"):
            continue
        group = _IDENTITIES[word]
        yield "Who", "主体提及", group, start, end
        role = _role(before, group, after)
        if role:
            yield "Who", _ROLE_CATEGORY[role], role, start, end
        if group == "亲属及监护人" and word not in {"监护人", "继承人"}:
            yield "Who", "涉及方", "亲属", start, end
