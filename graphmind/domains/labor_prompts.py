"""Public wording for the workbench. No evaluation labels or conversation logs."""

# Every opening must lead to a supported scenario. Keep alternative readings of
# the same prefix near the front, so short drafts don't all suggest one topic.
OPENINGS = (
    "公司没给我一份合同",
    "公司没给我加班费，怎么算？",
    "公司没和我签合同",
    "公司没有和我签劳动合同",
    "公司让我周末加班，加班费怎么算？",
    "我没拿到劳动合同",
    "我加班了，加班费怎么算？",
    "我每年有几天带薪年假？",
    "我没签劳动合同",
    "我没有签过劳动合同",
    "我手上没有劳动合同",
    *(f"我周{day}加班了，工资怎么算？" for day in "六日一二三四五"),
    "我想问一下年假能休几天？",
    "周末加班费怎么算？",
    "老板让我周六加班，加班费怎么算？",
    "没签劳动合同",
    "没拿到劳动合同",
    "劳动合同没拿到",
    "工伤申请有时间限制吗？",
    "工伤认定申请时限是多久？",
    "我想申请工伤认定，最晚什么时候申请？",
    "我想问加班费怎么算？",
    "我想问工伤认定的申请时限",
    "劳动合同签了，公司没给我一份",
    "签了合同，公司没给我一份",
    "加班费怎么算？",
    "周六加班能调休吗？",
    "休息日加班有加班费吗？",
    "法定节假日加班，工资怎么算？",
    "年假有几天？",
    "连续工作满一年了，年假有几天？",
    "申请工伤认定有时间限制吗？",
    "工伤认定最迟什么时候申请？",
    "职业病申请工伤认定有期限吗？",
)


def prompts(index):
    # Broader graph terms belong in lookup only. They need no dialogue policy.
    terms = dict.fromkeys(
        term
        for node in index.snapshot.nodes
        if node.kind in {"Issue", "Law"}
        for term in (node.name, *node.aliases)
    )
    return {
        "dialogue": OPENINGS,
        "search": tuple(terms),
        "starters": ("公司没", "我想", "加班", "工伤"),
        # Fill these only with a number already present in the draft.
        "patterns": (
            "累计工作{n}年，年假有几天？",
            "我累计工作{n}年，年假有几天？",
            "我连续工作{n}年，年假有几天？",
            "我加班了{n}小时，加班费怎么算？",
            "我在公司加班了{n}小时，加班费怎么算？",
        ),
    }
