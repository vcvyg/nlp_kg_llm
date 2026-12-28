"""Address resolution over the actual snapshot and conservative fallbacks."""

import re
from dataclasses import replace

import pytest

from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_locations import locate
from graphmind.knowledge import build


@pytest.fixture(scope="module")
def nodes():
    return {node.name: node for node in build(dataset()).nodes}


def test_whole_snapshot(nodes):
    articles = [n for n in nodes.values() if n.kind == "Article"]
    assert len(articles) == 1457
    for node in articles:
        fields = locate(node)
        assert fields["locator"] == node.sources[0].locator
        assert fields["url"] == node.sources[0].document
        assert fields["version"] == node.sources[0].version
        assert fields["article"] == dict(node.properties)["label"]
        assert fields["locator"].startswith("《" + fields["document"] + "》")
        assert fields.get("chapter") == dict(node.properties).get("chapter")
        assert fields.get("section") == dict(node.properties).get("section")
        assert "start" not in fields and "item" not in fields
        for line in node.description.split():
            if re.match(r"[（(]", line) and node.description.count(line) == 1:
                p = locate(node, line)
                assert "item" in p, node.name
                assert node.description[int(p["start"]) : int(p["end"])] == line


def test_item_changes_with_the_same_article(nodes):
    node = nodes["劳动法第四十四条"]
    for q, item in [("百分之二百", "第二项"), ("百分之三百", "第三项")]:
        p = locate(node, q)
        assert p["document"] == "中华人民共和国劳动法"
        assert p["chapter"] == "第四章 工作时间和休息休假"
        assert p["item"] == item
        assert p["locator"] == "《中华人民共和国劳动法》第四十四条" + item
        assert "paragraph" not in p
    for q in ["", "   ", "不在原文", "劳动者"]:
        assert locate(node, q) == locate(node)
    assert "item" not in locate(node, node.description)


def test_paragraph_item_and_explicit_subitem(nodes):
    assert locate(nodes["劳动合同法第十六条"], "各执一份")["paragraph"] == "第二款"
    assert locate(nodes["工伤保险条例第十七条"], "30日内")["paragraph"] == "第一款"
    assert (
        locate(nodes["职工带薪年休假条例第三条"], "年休假10天")["paragraph"] == "第一款"
    )
    location = locate(nodes["工伤行政案件规定第七条"], "不可抗力")
    assert location["locator"].endswith("第七条第二款第一项")
    assert "subitem" not in location
    fixture = replace(
        nodes["劳动法第四十四条"], description="引言： （一）事项： 1.甲； 2.乙。"
    )
    assert locate(fixture, "乙")["subitem"] == "第二目"
    broken = replace(fixture, description="引言： （三）事项。")
    assert "item" not in locate(broken, "事项")


def test_filtered_article_annex_and_incomplete_sources(nodes):
    article = nodes["劳动争议解释（一）第三十二条"]
    p = locate(article, article.description)
    assert p["paragraph"] == "第二款" and p["locator"].endswith("第三十二条第二款")
    annex = locate(nodes["女职工劳动保护特别规定附录"], "矿山井下作业")
    assert annex["annex"] == "附录" and "article" not in annex and "item" not in annex
    assert locate(replace(article, sources=())) == {}
    assert locate(nodes["劳动者"]) == {}
