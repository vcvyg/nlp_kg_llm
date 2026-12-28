"""Mutation checks for the semantic audit and a few non-negotiable examples."""

from types import SimpleNamespace

import pytest

from evaluation.norm_audit import PRIORITY, PROBES, Probe, assess, audit, evaluate


def event(mode, *pairs, start=0, source="1"):
    links = tuple(SimpleNamespace(predicate=p, value=v) for p, v in pairs)
    return SimpleNamespace(
        mode=mode,
        action="支付",
        relations=links,
        source=source,
        start=start,
        end=start + 10,
    )


PAYER = ("支付义务人", "用人单位")
RECIPIENT = ("报酬享有人", "劳动者")
CROSS = ("支付义务人", "劳动者")
CHECK = Probe("manual:8", "用人单位", "义务", "支付", (PAYER, RECIPIENT), (CROSS,))


def test_empty_partial_and_wrong_role_are_not_positive():
    assert assess(CHECK, [])["status"] == "missing_action"
    assert (
        assess(CHECK, [event("义务", PAYER), event("义务", RECIPIENT)])["status"]
        == "incomplete"
    )
    assert assess(CHECK, [event("禁止", PAYER, RECIPIENT)])["missing"] == [
        ("mode", "义务")
    ]
    ok = event("义务", PAYER, RECIPIENT)
    assert assess(CHECK, [ok])["status"] == "matched"
    assert assess(CHECK, [ok, event("义务", CROSS)])["status"] == "conflict"


def test_forbid_leakage_across_sources_and_clauses():
    node = SimpleNamespace(id="1", properties={"document_id": "manual", "number": "8"})
    row = SimpleNamespace(
        node=node, text="用人单位支付", start=0, end=10, locator="chapter 8"
    )
    events = [
        event("义务", PAYER, RECIPIENT, start=1),
        event("义务", PAYER, RECIPIENT, source="2"),
    ]
    assert audit([row], events, [CHECK])["outcomes"] == {"missing_action": 1}
    for rows in ([], [row, row]):
        with pytest.raises(ValueError, match="ambiguous or missing"):
            audit(rows, events, [CHECK])


def test_pinned_corpus_has_independent_checks():
    report = evaluate()
    assert report["documents"] == 29
    assert sum(report["outcomes"].values()) == report["checks"] == len(PROBES)
    assert "conflict" not in report["outcomes"]
    assert len({(p.article, p.prefix, p.action, p.mode) for p in PROBES}) == len(PROBES)
    # Catch regressions on the role switch, deontic force, conditional
    # exception, shared leads, filing windows, and rate/tenure separation.
    for check in report["cases"][: len(PRIORITY)]:
        if check["source"] in {
            "contract:28",
            "contract:21",
            "insurance:33",
            "labor:44",
            "leave:3",
            "injury:17",
        }:
            assert check["status"] == "matched", check
