"""Explicit labor intent boundaries. Short replies stay within the active scenario."""

import re

from graphmind.dialogue import Observation

from .labor_injury import InjuryPolicy
from .labor_leave import LeavePolicy
from .labor_overtime import OvertimePolicy
from .labor_rights import ContractPolicy

RULE_POLICIES = (ContractPolicy, OvertimePolicy, LeavePolicy, InjuryPolicy)


class ChooseTopic(ContractPolicy):
    @staticmethod
    def parse(text, pending, started):
        return Observation(
            {},
            stop="你提到了几件事。想先看加班工资、年假天数、劳动合同，还是工伤认定申请时限？",
        )


class LaborPolicy(ContractPolicy):
    @staticmethod
    def context_terms(topic, facts):
        """Translate confirmed slots only. Never include a question, answer or article ID."""
        if topic == "申请工伤认定":
            actor = {
                "worker": "工伤职工",
                "employer": "用人单位",
                "relative": "近亲属",
                "union": "工会组织",
            }
            cause = {"accident": "事故伤害发生", "occupational": "诊断、鉴定为职业病"}
            return (
                "工伤认定申请",
                actor[facts["applicant"]],
                cause[facts["injury_type"]],
            )
        if topic == "加班工资":
            day = {
                "workday": "延长工作时间",
                "rest_day": "休息日",
                "holiday": "法定休假日",
            }
            terms = (topic, day[facts["day_type"]])
            if facts["day_type"] == "rest_day":
                return (*terms, "安排补休" if facts["compensatory"] else "不能安排补休")
            return terms
        if topic == "带薪年休假":
            if not facts["continuous"]:
                return (topic, "连续工作未满一年")
            band = {
                "under10": "满1年不满10年",
                "under20": "满10年不满20年",
                "over20": "满20年",
            }
            return (topic, "连续工作满一年", "累计工作" + band[facts["tenure"]])
        return {
            "未订立书面合同": ("未订立书面劳动合同",),
            "已签未取得文本": ("劳动合同文本", "未交付劳动者"),
            "合同文本持有": ("劳动合同文本", "各执一份"),
        }.get(topic, ())

    @staticmethod
    def select(text, current):
        leave = LeavePolicy.matches(text)
        pay = OvertimePolicy.matches(text)
        contract = bool(re.search(r"合同|没签|签过|不用来|辞退", text))
        if InjuryPolicy.matches(text):
            if leave or pay or contract:
                return ChooseTopic
            return InjuryPolicy
        if (leave and (contract or "加班" in text)) or (
            contract and re.search("加班费|加班工资", text)
        ):
            return ChooseTopic
        if leave:
            return LeavePolicy
        if pay:
            return OvertimePolicy
        if contract or current in (LaborPolicy, ChooseTopic):
            return ContractPolicy
        return current


def controls(policy, turn, pending):
    """Only user-facing examples belong in the conversation controls."""
    if isinstance(policy, ChooseTopic):
        return (
            {},
            {},
            (
                "加班费怎么算？",
                "我每年有几天年假？",
                "我手上没有劳动合同",
                "申请工伤认定有时间限制吗？",
            ),
        )
    labels = policy.labels.copy()
    values = getattr(policy, "values", {})
    if turn.status == "clarify":
        options = policy.choices[pending]
    elif turn.status == "references":
        options = policy.choices.get("done", ())
        if isinstance(policy, ContractPolicy) and turn.facts.get("signed") is not False:
            options = ()
        if isinstance(policy, LeavePolicy):
            if not turn.facts["continuous"]:
                options = ("不对，连续工作满一年了",)
                labels.pop("tenure")
            else:
                options = tuple(
                    text
                    for band, text in (
                        ("under10", "不对，累计工作3年"),
                        ("under20", "不对，累计工作12年"),
                        ("over20", "不对，累计工作20年"),
                    )
                    if band != turn.facts["tenure"]
                )
        if isinstance(policy, InjuryPolicy):
            options = tuple(
                text
                for field, value, text in (
                    ("applicant", "employer", "不对，由单位申请"),
                    ("applicant", "worker", "不对，由我自己申请"),
                    ("applicant", "relative", "不对，由近亲属申请"),
                    ("applicant", "union", "不对，由工会申请"),
                    ("injury_type", "occupational", "更正，是职业病"),
                    ("injury_type", "accident", "更正，是事故受伤"),
                )
                if turn.facts[field] != value
            )
        if isinstance(policy, OvertimePolicy):
            day = turn.facts["day_type"]
            if day != "rest_day":
                labels.pop("compensatory")
            options = tuple(
                text for value, text in policy.corrections.items() if value != day
            )
    else:
        options = ()
    return labels, values, options
