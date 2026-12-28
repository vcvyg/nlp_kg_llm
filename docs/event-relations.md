# 从一句话到可查询的事件关系

在演示页选择「加班工资」，点右侧「关系图」。从第一轮开始，用右方向键推进。下方示例来自固定虚构案例，不需要模型密钥。

## 同一次加班，谁做了什么

“公司让我周六在长沙加班了三小时，加班费怎么算？”

| 起点 | 关系 | 终点 |
| --- | --- | --- |
| 公司 | participates，角色为安排方 | 加班 t1e1 |
| 我 | participates，角色为员工 | 加班 t1e1 |
| 加班 t1e1 | occurred_at | 周六 |
| 加班 t1e1 | located_at | 长沙 |
| 加班 t1e1 | lasted | 三小时 |

“周六”只表示发生时间。系统还不知道排班性质。没有说到的原因和方式留空，关系图中不生成占位节点。

补充“是休息日”和“公司明确说不能补休”后，两个条件事件通过 `qualifies` 指向同一次加班。只有领域策略声明了对应关系，且当前会话中只有一个明确肯定的目标事件，才会建立这条边。没有明确发生事件的泛问句不会凭空造出一次加班。

```mermaid
flowchart TD
    A[公司] -->|安排方| E[加班]
    B[我] -->|员工| E
    D[第 2 轮日期性质] -->|补充说明| E
    C[第 3 轮补休安排] -->|补充说明| E
    D -->|确认| X[休息日]
    C -->|确认| Y[不能安排补休]
    R[加班工资答复规则] -->|要求| X
    R -->|要求| Y
    R -->|引用| F[劳动法第四十四条第二项原句]
```

「匹配规则」从左到右显示满足条件、匹配规则、引用依据。点任一条件可继续回溯到原话。点蓝色条文查看引用。第四轮改为法定节假日时，规则和引用片段一同切换。第五轮改回休息日时，系统需要重新询问补休，旧引用不会复活。

## 查询和复现

```bash
python3 -S -m graphmind defense
python3 -S -m graphmind analyze "公司让我周六在长沙加班了三小时，加班费怎么算？" "是休息日" "公司明确说不能补休"
python3 -S -m graphmind rules --domain labor_rights
```

对话 API 的 `current.relations` 和命令行 `analyze` 的 `relations` 使用相同结构。每个顶点有类型和 ID，每条边都指向图中存在的两个顶点。Python 可按角色、谓词、起点或终点过滤。

```python
from graphmind.__main__ import session_for
from graphmind.domains import LOADERS
from graphmind.knowledge import build
from graphmind.query import Index

session = session_for(Index(build(LOADERS["labor_rights"]())))
turn = session.step("公司让我周六在长沙加班了三小时，加班费怎么算？")
print(turn.relations.match(right="t1e1", role="安排方"))
session.step("是休息日")
turn = session.step("公司明确说不能补休")
print(turn.relations.facts())
print(turn.relations.match(predicate="supported_by"))
```

## 哪些边能影响回答

- **会话层**。What 是事件中心，Who 是带角色的参与边。When 区分发生时间、涉及时间和时长。Where、Why、How 分别映射到地点、陈述理由和方式。转述内容另存为 `content`。相同参与者可在不同事件扮演不同角色。显式“然后”“所以”才可能产生 `before` 和 `causes`。一段理由不会自动变成两个事件之间的因果关系。
- **条件层**。只有直接陈述且取值明确的条件事件可以生成 `establishes`。否定可以确认一个值为假的条件，不确定和转述不能。系统按这些边读取本轮条件并与已验证的会话状态交叉检查。来源边保留轮次与原文字符区间。历史版本可在 `situation.superseded` 核对，不参加当前图匹配。
- **规则层**。`requires` 表示一条答复分支要求的条件，这些条件共同成立才匹配。`about` 关联议题，`responds_with` 保留完整的条件式答复，`supported_by` 仅连接本轮通过核验的依据。引用片段沿用答复中的高亮原句，未指定片段的辅助依据保留条文 ID。相似推荐不作为依据。
- **公共层**。`rules` 从四个场景的既有策略编译 19 个分支、20 个不同条件、19 个答复、6 个议题和 8 个依据，共 72 个节点、101 条关系。议题和依据沿用原图 ID，导出携带原图快照标识。此统计不能直接累加到原图。规则为项目配置，未经开放式法条抽取，也未穷尽法律适用前提。
- **领域边界**。通用图结构与查询在 [relations.py](../graphmind/relations.py) 中。领域模块声明角色、可选条件、补充说明的作用范围和证据核对方法。会话图留在请求内，不把个人陈述合并到公共图。当前不处理多次加班的跨轮指代。
