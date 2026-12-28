"""One replay path for the workbench, the portable server and HTML export."""

from .dialogue import Conversation
from .domains import CONTROLS, POLICIES


def respond(index, retriever, messages):
    domain = index.snapshot.domain
    if (
        not isinstance(messages, list)
        or not 1 <= len(messages) <= 8
        or any(
            not isinstance(m, str) or not m.strip() or len(m) > 300 for m in messages
        )
    ):
        raise ValueError("请提交 1 至 8 条非空陈述，每条不超过 300 字。")
    session = Conversation(index, POLICIES[domain](), retriever=retriever)
    turns = [session.step(text) for text in messages]
    current = turns[-1]
    controls = CONTROLS.get(domain)
    labels, values, choices = (
        controls(session.policy, current, session.pending) if controls else ({}, {}, ())
    )
    return {
        "history": [turn.message for turn in turns[:-1]],
        "labels": labels,
        "values": values,
        "choices": choices,
        "current": current,
        "pending": session.pending if current.status == "clarify" else None,
    }
