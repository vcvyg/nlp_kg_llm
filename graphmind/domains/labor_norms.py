"""Evidence spans for normative language in the labor corpus.

The caller binds each span to its source clause. These lexical candidates
neither resolve cross-clause scope nor assert that a rule applies to a case.
"""

import re
from collections.abc import Iterator

# Modal verbs introduce predicates. Keep their objects and polarity, and avoid
# treating a second verb embedded in the object as an independent entitlement.
_MODAL = re.compile(
    r"(?P<prohibit>不得|不应当|不可以|禁止|严禁|不准)"
    r"|(?P<release>无需|无须|不必|不需要|免于)"
    r"|(?P<right>享有(?!的)|(?<!所)有权(?!利|的|机关|部门))"
    r"|(?P<permit>可以(?![^，]{1,10}的(?:信息|材料|文件)))"
    r"|(?P<duty>应当|必须|应(?=在|自|由|于|按|向|以|及时|依法|支付|当场|告知)|^支付(?=不低于))"
)
_MODAL_KINDS = {
    "prohibit": "禁止行为",
    "release": "义务豁免",
    "right": "法定权利",
    "permit": "许可行为",
    "duty": "法定义务",
}
# Distinguish the outcome from the modality of a decision (e.g. 应当不予受理).
_OUTCOMES = {
    (
        "程序裁判",
        "否定处理",
    ): r"不予以?(?:支持|受理|执行|批准|认定|登记|颁发|许可|支付|采纳)(?!的?裁定书)|(?:裁定|判决)?驳回(?=起诉|申请|原告)",
    (
        "程序裁判",
        "肯定处理",
    ): r"应予(?:以)?(?:支持|受理|执行|批准|认定)|予以(?:支持(?!、?配合)|受理|执行|批准|认定|登记|颁发|许可|采纳)",
    ("程序裁判", "法律认定"): r"视为|认定为|确认为|属于(?:劳动争议|工伤)",
    (
        "法律后果",
        "民事责任",
    ): r"承担(?:连带|相应|共同|民事|赔偿|补充|清偿|侵权|违约)*(?:民事|连带|赔偿|清偿|侵权|违约)责任",
    ("法律后果", "刑事责任"): r"(?:追究|承担)刑事责任|以[^，]{2,16}罪追究",
    (
        "法律后果",
        "责令整改",
    ): r"责令(?:限期|立即|其)?(?:改正|整改|纠正|支付|退还|退回|补缴|缴纳|停止|关闭|停产|停业|拆除|撤出|限期办理)",
    (
        "法律后果",
        "行政处罚",
    ): r"给予(?:行政|治安管理)?处罚(?!的)|给予警告|并?处(?=[^，]*罚款)|没收违法所得|吊销(?!或者)|撤销[^，]{0,20}许可证",
    ("法律后果", "处分"): r"给予(?:行政|相应|纪律)?处分|依法处分",
    (
        "规范效力",
        "生效废止",
    ): r"自[^，]{2,30}起(?:施行|生效)|同时废止|即行废止|发生法律效力(?!的)",
}
_RULES = tuple((kind, re.compile(expr)) for kind, expr in _OUTCOMES.items())
_DEFINITION = ("What", "概念", "定义术语")
_MEANING = ("What", "概念", "法定释义")
_SCOPE = ("What", "规范效力", "适用范围")
_PURPOSE = ("Why", "立法目的", "制定目的")
_CAUSE = ("Why", "事实原因", "致因事由")
_CONDITION = ("Why", "适用条件", "前置条件")
_EXCEPTION = ("Why", "例外条件", "排除事由")
_BASIS = ("Why", "引用依据", "规范依据")
CATEGORIES = (
    *(("What", "权利义务", kind) for kind in _MODAL_KINDS.values()),
    *(("What", *key) for key in _OUTCOMES),
    _DEFINITION,
    _MEANING,
    _SCOPE,
    _PURPOSE,
    _CAUSE,
    _CONDITION,
    _EXCEPTION,
    _BASIS,
)

_ITEM = re.compile(r"^[（(][一二三四五六七八九十百0-9]+[）)]")
_CLAUSE = re.compile(r"[^，,：:]+")
_DEFINE = re.compile(
    r"(?:本(?:条例|法|条|规定)所称|前款规定的)?([^，,：:]+?)[，,]?是指(.+)"
)
_PURPOSE_START = re.compile(r"^为.+?(?=[，,](?:根据|依据|依照|结合|制定|作出如下解释))")
# A title, document shorthand or express reference is required. 根据实际情况
# and 按照合法、公平原则 do not identify a normative source.
_NUMBER = r"[一二三四五六七八九十百零0-9（）()]+"
_LOCATOR = rf"第{_NUMBER}(?:、{_NUMBER})*[条款项](?:、?第{_NUMBER}[条款项])*"
_STATUTE = r"(?:宪法|劳动法|公司法|公务员法|刑法|企业破产法|治安管理处罚法|职业病防治法|监察法|民事诉讼法|劳动合同法|调解仲裁法)"
_BASIS_EXPR = re.compile(
    r"(?:依据|依照|根据|按照|遵照)(?:"
    r"《[^》]+》(?:[、和及]《[^》]+》)*(?:[和及]有关法律)?"
    r"|本(?:法|条例|规定|办法|解释|条)|前[两三]?款"
    rf"|{_LOCATOR}|{_STATUTE}(?:和{_STATUTE})?"
    r"|(?:国家|国务院|法律|行政法规|有关法律|有关行政法规)(?:、行政法规)?(?:有关|的)?规定"
    rf")(?:{_LOCATOR})?(?:的?(?:有关)?规定)?"
)
_CAUSE_EXPR = re.compile(
    r"(?<!可)以(?!及|上|下)[^，]+?为由"
    r"|(?<!原)(?:非因|由于|因(?!素|此|果))[^，]+?(?=而|致使|导致|所?造成|无法|并?不能|降低|不按|被|不得|发生(?:的)?争议|的除外|$)"
)
_NEGATED = re.compile(
    r"(?:不|无|未|非|没有|不再|不得|不得再|不应当|未依法|不依法|不予|不能|不得以|无需|无须|不应|免于|尚未|不可以|不得依法|不属于)$"
)


_PRECONDITION = re.compile(
    r"(?:的|(?<![小及按])时|情形之一)$"
    r"|^(?:未?经.+(?:批准|同意|确认|协商一致)|违反.+规定|(?:如果|若|如有).+)$"
)


def _predicate(pattern, part):
    # Titles, statutory quotations and negated mentions are not commands.
    for match in pattern.finditer(part):
        if pattern is _MODAL and re.match(
            r"(?:应当|必须|应)(?:依法|及时|按时|足额|按月|每月|按期|一次性|先行)*(?:缴纳|支付|给付|承担|缴存)的",
            part[match.start() :],
        ):
            continue
        before = part[: match.start()]
        if _NEGATED.search(before):
            continue
        if (
            "《" in before.split("》")[-1]
            or "“" in before.split("”")[-1]
            or before.count('"') % 2
        ):
            continue
        return match
    return None


def _predicate_end(text, right, part, modal):
    # A comma can separate an introductory qualifier from the action.
    after = part[modal.end() :]
    qualifier = re.fullmatch(
        r"(?:依照|按照|按|依据|根据).+(?:规定|原则|标准|约定|职责|要求)", after
    )
    reason = (
        modal.group() == "不得"
        and after.startswith("因")
        and text[right + 1 :].startswith(("而", "降低"))
    )
    if qualifier or reason:
        continuation = _CLAUSE.search(text, right)
        if continuation and not _MODAL.match(continuation.group()):
            return continuation.end()
    return right


def find(text: str) -> Iterator[tuple[str, str, str, int, int]]:
    """Yield registered paths and half-open offsets in one original sentence."""
    first = _ITEM.match(text)
    start = first.end() if first else 0
    definition = _DEFINE.match(text, start)
    if definition:
        yield (*_DEFINITION, *definition.span(1))
        yield (*_MEANING, *definition.span(2))

    purpose = _PURPOSE_START.match(text)
    if purpose and re.search(r"制定|作出如下解释", text):
        yield (*_PURPOSE, *purpose.span())

    for clause in _CLAUSE.finditer(text, start):
        part = clause.group()
        left, right = clause.span()
        for ref in _BASIS_EXPR.finditer(part):
            if not _NEGATED.search(part[: ref.start()]):
                yield (*_BASIS, left + ref.start(), left + ref.end())
        for reason in _CAUSE_EXPR.finditer(part):
            yield (*_CAUSE, left + reason.start(), left + reason.end())

        if definition:
            continue
        if part.endswith("除外") or (
            part.startswith("除")
            and part.endswith("外")
            and not text[right + 1 :].startswith(("还", "又", "另", "并"))
            and not part.startswith(
                ("除依法承担", "除依法享有", "除责令", "除补缴", "除依照")
            )
        ):
            yield (*_EXCEPTION, left, right)
            continue
        if re.match(
            r"(?:不?适用(?:本|其|国家|集体合同)|[^《》]+?适用于|[^《》]*不适用)", part
        ):
            if part.startswith("适用本") and left > start:
                yield (*_SCOPE, start, right)
            else:
                yield (*_SCOPE, left, right)
        if len(part) >= 2 and _PRECONDITION.search(part):
            yield (*_CONDITION, left, right)
            continue

        modal = _predicate(_MODAL, part)
        if modal:
            end = _predicate_end(text, right, part, modal)
            if end - left - modal.end() >= 2:
                yield (
                    "What",
                    "权利义务",
                    _MODAL_KINDS[modal.lastgroup],
                    left + modal.start(),
                    end,
                )
        for key, pattern in _RULES:
            match = _predicate(pattern, part)
            if not match:
                continue
            if (
                modal
                and modal.lastgroup in {"prohibit", "release"}
                and modal.start() < match.start()
            ):
                continue
            yield ("What", *key, left + match.start(), right)
