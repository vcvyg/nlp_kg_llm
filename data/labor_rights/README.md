# 劳动权益语料与知识图谱

本数据集用于劳动权益检索、条文定位和知识图谱实验。快照日期为 **2026-12-25**，覆盖 9 部法律、16 部行政法规和 4 份司法解释。29 份文件共 1,457 条正文、149 个章和 1 份单列附录。部分综合性法律收录了全文，其中也包含超出劳动关系范围的条文。

[文件清单](manifest.json) · [原始文本](raw) · [议题索引](topics.json) · [节点](graph/nodes.csv) · [关系](graph/edges.csv) · [来源](graph/sources.csv) · [版本](graph/version.json)

![劳动权益领域全图](../../docs/assets/graphmind-labor-map.png)

## 数据来源与可用范围

文本源自[国家法律法规数据库](https://flk.npc.gov.cn/)，经 [whthomas/china-laws 的固定提交](https://github.com/whthomas/china-laws/tree/ad01d59b1b2111930c281454a53d1ea7f0d92027)取得。保留上游 Markdown 原始字节和元数据。清单逐份记录上游路径、Git 对象 ID、SHA-256、标题、简称和预期条数。遵循[上游数据说明](https://github.com/whthomas/china-laws/blob/ad01d59b1b2111930c281454a53d1ea7f0d92027/README.md)，用于学习研究。正式引用请回到官方发布文本核对。

- 版本使用公布日期，施行日期单独保存。源文件缺少施行日期时留空。构建时只接受来源标注有效、公布日期及已知施行日期不晚于快照日的版本。
- [最高人民法院劳动争议司法解释（二）第二十一条](https://www.court.gov.cn/fabu/xiangqing/472691.html)明确废止解释（一）第三十二条第一款。原始文件保留两款，默认索引仅收第二款，节点记录排除说明，另建一条指向该条的部分废止关系。该规则只处理这一处已核实的变化。
- 本版没有逐款核验所有法律的时效，也不根据案件日期回溯旧法。遇到法规变更、地方标准或个案判断，需要另行核验。数据不含个人咨询、裁判文书或自动生成的问答对。

## 图中一条边表示什么

| 关系 | 数量 | 方向与生成方式 |
| --- | ---: | --- |
| PART_OF | 1,607 | 条、章或附录指向所属文件，来自文档结构 |
| IN_CHAPTER | 1,307 | 条指向所在章，文件无章时略过 |
| CITES | 125 | 条文指向明确援引的条文，含 42 条跨文件引用 |
| MENTIONS | 1,745 | 条文或附录指向原文出现的主体、概念，仅表示词面出现 |
| REFERENCES | 178 | 67 个整理的议题指向相关条文或附录，供检索和人工核对 |
| REPEALS_PARA_1 | 1 | 新解释条文指向受影响的旧条文，仅涉及第一款 |

图中共 **1,738 个节点、4,963 条有向边**。正文和结构节点之外还有 67 个议题、13 类主体和 22 个概念。议题和别名是检索标注，官方来源定位的是关联原文。引用解析只识别库内明示的文件名、简称、“本法”等自指和紧随的并列条号，不推断“前条”、跨段省略、条号区间或未收录文件的引用。

例如，“加班费”命中议题“加班工资”，能找到《劳动法》第四十四条、《劳动合同法》第三十一条和劳动争议解释（一）第四十二条。继续展开任一条文，可以查看其所属文件、原文、出处和相邻节点。

![加班工资议题与三份文件中的条文](../../docs/assets/graphmind-overtime.png)

## 重建与复核

在仓库根目录使用 Python 3.10 或以上版本，构建和检索只依赖标准库。

```bash
python -m graphmind audit --domain labor_rights --tables output/labor_tables --output output/snapshots
python -m graphmind lookup --domain labor_rights 加班费
python -m graphmind lookup --domain labor_rights 劳动合同法第16条
python -m pytest -q tests/test_graphmind_corpus.py
```

[通用导入器](../../graphmind/pipeline.py)校验路径、文档标识、原始字节摘要、编码、片段唯一性和来源。[劳动领域适配器](../../graphmind/domains/labor_corpus.py)负责标题、章、节、条、附录、条号连续性、局部废止、词表和引文解析。[公共建图器](../../graphmind/knowledge.py)按领域、类型和规范名确定节点 ID，合并来源并隔离冲突。隔离记录非空时禁止发布 CSV。更换语料只需提供对应的分段与抽取函数，设备手册复用流程见[测试](../../tests/test_graphmind_corpus.py)。

文件名称和条号共同标识条文。“劳动法第十条”与“劳动合同法第十条”分别建点。正文保留措辞，统一空白，去掉目录、页码和标题标记。原始段落版式见原文件。CSV 为 UTF-8，使用以下键连接各表。

| 表 | 读取方法 |
| --- | --- |
| nodes.csv | 按 kind 等于 Article 过滤即可得到条文数据集。description 为正文，aliases 和 properties 为 JSON，后者包含 document_id、number、label 和可用的章节目次。 |
| edges.csv | left、right 关联 nodes.csv 的 row。predicate 为有向关系类型。 |
| sources.csv | 节点与边的 sources 以竖线分隔，关联本表 row，可查 document、version 和 locator。 |
| version.json | 保存领域、模式版本、统计和内容摘要。row 仅在同一快照内可用，跨快照按节点 id 对齐。 |

更新语料时先核对官方版本，更新原始文件和清单，再复核条号调整、局部废止、议题映射与预写回复的依据。导出到新目录并检查差异后，再一起更新表格、测试和文档。日常运行不会下载新资料、写入 Neo4j 或将会话内容加入公共图谱。
