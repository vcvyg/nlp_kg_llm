"""Explicit labor intent boundaries. Short replies stay within the active scenario."""

import re

from graphmind.dialogue import Observation

from .labor_leave import LeavePolicy
from .labor_overtime import OvertimePolicy
from .labor_rights import ContractPolicy


class ChooseTopic(ContractPolicy):
    @staticmethod
    def parse(text, pending, started):
        return Observation(
            {}, stop="你提到了几件事。想先看加班工资、年假天数，还是劳动合同？"
        )


class LaborPolicy(ContractPolicy):
    @staticmethod
    def select(text, current):
        leave = LeavePolicy.matches(text)
        pay = OvertimePolicy.matches(text)
        contract = bool(re.search(r"合同|没签|签过|不用来|辞退", text))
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
        return {}, {}, ("加班费怎么算？", "我每年有几天年假？", "我手上没有劳动合同")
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
