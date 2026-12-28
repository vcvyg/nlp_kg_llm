"""Literal time, measure, procedure and place mentions in the labor corpus.

A match identifies wording in the source. It does not resolve the parties, choose
an applicable rate or infer a calendar deadline. Offsets refer to unmodified text.
"""

import re
from collections.abc import Iterator

_NUMBER = r"(?:\d+(?:[.．]\d+)?|[零〇一二两三四五六七八九十百千万]+)"
_DATE = rf"(?:\d{{4}}|[零〇一二三四五六七八九]{{4}})年{_NUMBER}月{_NUMBER}日"
_BOUND = r"(?:不得超过|不得低于|不得少于|不少于|不超过|不低于|不高于|至少|最多|最长|超过|低于|高于|不足|不满|已满|年满|未满|满)?"
_LIMIT = r"(?:以上|以下|以内|以外)?"
_PERIOD = rf"{_NUMBER}(?:个工作日|工作日|个?月|小时|分钟|周年|年|天|日)"
_MONTH = rf"(?:{_NUMBER}|半)个月"
_RATE = rf"(?:百分之{_NUMBER}|\d+(?:[.．]\d+)?[%％])"
# Keep ranges split into their two literal bounds, including the comparison
# words. Dates and specific periods take priority over a generic duration.
_QUANTITIES = (
    ("When", "资料时间", "条文日期", _DATE),
    ("When", "日期性质", "月日", rf"{_NUMBER}月{_NUMBER}日(?:[至、]{_NUMBER}日)*"),
    ("When", "事件时间", "相对日期", rf"第{_PERIOD}|前一日|次日"),
    ("When", "年龄条件", "年龄界限", rf"{_BOUND}{_NUMBER}周岁{_LIMIT}"),
    ("When", "工作时长", "连续工作", rf"连续工作{_BOUND}{_PERIOD}{_LIMIT}"),
    (
        "When",
        "工作时长",
        "累计工龄区间",
        rf"累计工作{_BOUND}{_PERIOD}{_LIMIT}(?:不满{_PERIOD})?",
    ),
    (
        "When",
        "法定期限",
        "期限限制",
        rf"(?:提前{_PERIOD}|{_PERIOD}(?:之内|以内|内|前|后))",
    ),
    (
        "How",
        "计算标准",
        "工资月数",
        rf"{_BOUND}{_MONTH}(?:至{_MONTH})?的?(?:本人|统筹地区上年度职工月平均)?工资(?!标准)",
    ),
    (
        "When",
        "时间长度",
        "持续时长",
        rf"{_BOUND}(?:{_PERIOD}|半个月|半年|半天){_LIMIT}",
    ),
    ("How", "金额标准", "金额界限", rf"{_BOUND}{_NUMBER}万?元{_LIMIT}"),
    (
        "How",
        "计算标准",
        "比例下限",
        rf"(?:不低于|不得低于|不少于|不得少于)(?:本人工资的?|工资的?)?{_RATE}|{_RATE}以上",
    ),
    ("How", "计算标准", "比例上限", rf"(?:不高于|不得超过|不超过){_RATE}|{_RATE}以下"),
    ("How", "计算标准", "百分比", _RATE),
    ("How", "计算标准", "费率", rf"(?:万分之|千分之){_NUMBER}|{_NUMBER}‰"),
    ("How", "计算标准", "倍率", rf"{_BOUND}{_NUMBER}倍{_LIMIT}"),
    ("How", "计算标准", "负重标准", rf"{_BOUND}{_NUMBER}(?:公斤|千克){_LIMIT}"),
    (
        "How",
        "计算标准",
        "人数标准",
        rf"(?<![第零〇一二两三四五六七八九十百千万\d]){_BOUND}{_NUMBER}人{_LIMIT}(?!民)",
    ),
)
# These can legitimately contain a quantity, e.g. an enactment with its date.
_MENTIONS = (
    (
        "When",
        "起算时间",
        "法定起点",
        r"[自从][^，,。；;：:、\s]{1,32}?之日起|(?:事故伤害发生|劳动关系终止|用工|被诊断、鉴定为职业病)之日(?:起)?",
    ),
    ("When", "时效", "时效期间", r"(?:仲裁|诉讼)时效(?:期间)?"),
    (
        "When",
        "事件时间",
        "期满",
        r"(?:劳动合同|合同|医疗|试用|停工留薪|服务|任期|服务协议)期满|(?:期限|有效期|任期)届满",
    ),
    (
        "When",
        "事件时间",
        "发生时间",
        r"(?:劳动合同解除或者终止|解除或者终止劳动合同|劳动关系终止|离职|入职|上岗|离岗|退休|分娩|生育|工伤发生|事故发生)(?:之日|当日|之前|之后|时|前|后)",
    ),
    (
        "When",
        "事件时间",
        "适用期间",
        r"(?:医疗|试用|停工留薪|服务|哺乳|孕|产|经)期内|(?:试用|怀孕|因工外出|医学观察|在岗|在职|婚丧假|培训|劳动关系存续|领取失业保险金|失业|任职|产假|被借调|仲裁|行政诉讼|工作)期间",
    ),
    (
        "When",
        "工作时长",
        "工时限制",
        rf"每[日周月](?:工作时间|工作)?(?:累计)?{_BOUND}{_NUMBER}小时",
    ),
    ("When", "年龄条件", "退休年龄", r"法定退休年龄"),
    ("When", "日期性质", "工作日类别", r"法定休假日|法定节假日|法定节日|休息日|工作日"),
    (
        "When",
        "频次",
        "周期",
        rf"每(?:隔)?(?:{_NUMBER}个?|半)?(?:小时|工作日|日|天|周(?!岁)|月|季度|年)|按(?:日|周(?!岁)|月|季度|年)(?!龄|度)|(?<![不固规指约法一])定期(?!限|间)",
    ),
    ("When", "频次", "次数", rf"{_BOUND}{_NUMBER}次{_LIMIT}(?!性)"),
    (
        "When",
        "资料时间",
        "施行时间",
        rf"(?:自?{_DATE}起?|自(?:公布|发布)之日起|公布之日起)施行",
    ),
    (
        "When",
        "资料时间",
        "废止时间",
        rf"(?:自?{_DATE}起?|同时|自(?:公布|发布)之日起)废止",
    ),
    (
        "How",
        "计算标准",
        "工资基准",
        r"最低小时工资标准|最低工资标准|上年度职工月平均工资|月平均工资|平均工资|本人工资",
    ),
    (
        "How",
        "计算标准",
        "工资比例",
        rf"(?:本人工资|平均工资|工资)的?{_RATE}(?:至{_RATE})?",
    ),
    ("How", "计算标准", "伤残等级", rf"(?:{_NUMBER}级?[至、])?{_NUMBER}级伤残"),
    (
        "How",
        "计算标准",
        "作业等级",
        rf"第{_NUMBER}级(?=、第|的?作业|体力劳动|冷水作业|低温作业|高处作业)",
    ),
    ("How", "计算标准", "年休假天数", rf"年休假{_NUMBER}天"),
    (
        "How",
        "办理方式",
        "订立形式",
        r"书面劳动合同|口头协议|书面协议|书面合同|电子劳动合同",
    ),
    (
        "How",
        "办理方式",
        "协商方式",
        r"书面协商|平等协商|集体协商|民主协商|协商解决|协商确定",
    ),
    ("How", "办理方式", "持有份数", rf"各执{_NUMBER}份|一式{_NUMBER}份"),
    (
        "How",
        "办理方式",
        "申请路径",
        r"申请(?:劳动(?:争议)?)?仲裁|申请(?:工伤认定|劳动能力鉴定|行政复议|调解|强制执行)|提起(?:行政|民事)?诉讼",
    ),
    (
        "How",
        "办理方式",
        "审批备案",
        r"(?<![申通已])(?:报经?|经)[^，、。；：\s]{0,16}?(?:国务院|政府|部门|委员会|主任|负责人|工会|法院|机构)(?:备案|批准|核准|审批)",
    ),
    (
        "How",
        "实施方式",
        "签署方式",
        r"签字或者盖章|签字或盖章|签名或者盖章|签字|签名|盖章|按指印",
    ),
    (
        "How",
        "实施方式",
        "通知渠道",
        r"书面(?:通知|告知|送达)|口头(?:通知|告知)|公告送达|直接送达|邮寄送达|向社会公示|向劳动者公示|信息公示栏|张贴责令支付文书",
    ),
    (
        "How",
        "实施方式",
        "沟通或操作渠道",
        r"口头或者书面方式|书面形式|口头形式|书面方式|电子形式|信息比对|自助认证|网络平台|服务窗口|上门服务",
    ),
    (
        "How",
        "实施方式",
        "支付形式",
        r"货币形式|现金支付|银行转账|一次性?(?:支付|发给|缴纳|领取|补缴)|按月(?:支付|发给|缴纳|领取|发放)",
    ),
    (
        "How",
        "实施方式",
        "调查取证",
        r"现场检查|实地核查|抽样取证|查阅、复制|查阅或者复制|录音|录像|拍照|照相",
    ),
    (
        "Where",
        "办理地域",
        "受理范围",
        r"劳动合同履行地|合同履行地|用人单位用工所在地|(?:用人单位|用工单位|劳动争议仲裁委员会|劳动争议仲裁机构|人民调解委员会|分支机构|项目|医疗卫生机构|用工|单位)所在地|户籍所在地|户籍地|住所地|经常居住地|参保地|就业地|注册地|登记地",
    ),
    (
        "Where",
        "地域范围",
        "行政区域",
        r"中华人民共和国境内|中国境内|本行政区域(?:内)?|本区域内|本地区|跨?统筹地区|跨省、自治区、直辖市|跨地区|异地",
    ),
    (
        "Where",
        "空间位置",
        "事件发生地",
        r"工作(?:场所|地点|岗位|地)|高毒作业场所|作业场所|作业区域|劳动场所|生活场所|密闭空间|高压室|矿山井下|单位宿舍|生产经营场所|经营场所|经营场地|事故现场|施工现场|上下班途中|因工外出期间的工作场所|办公场所|服务场所",
    ),
)

CATEGORIES = tuple(entry[:3] for entry in _QUANTITIES + _MENTIONS)
_MEASURES = re.compile("|".join(f"({pattern})" for *_, pattern in _QUANTITIES))
_PATTERNS = tuple((entry[:3], re.compile(entry[3])) for entry in _MENTIONS)


def find(text: str) -> Iterator[tuple[str, str, str, int, int]]:
    """Yield half-open spans for one clause; never normalize the source text."""
    for match in _MEASURES.finditer(text):
        yield (*CATEGORIES[match.lastindex - 1], *match.span())
    for category, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            yield (*category, *match.span())
