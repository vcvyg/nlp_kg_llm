# Qwen 与 OpenAI 对照实验

**当前状态**　密钥留空，真实模型待测。默认命令只在本机运行。开题演示可在「评测结果」查看规则基线，无需注册账号。

## 以后在哪里填

| 服务 | 必填环境变量 | 可选模型变量 | 本次预设 |
| --- | --- | --- | --- |
| [硅基流动中国站](https://cloud.siliconflow.cn/account/ak) | `SILICONFLOW_API_KEY` | `GRAPHMIND_SILICONFLOW_MODEL` | `Qwen/Qwen3-8B` |
| [OpenAI](https://platform.openai.com/api-keys) | `OPENAI_API_KEY` | `GRAPHMIND_OPENAI_MODEL` | `gpt-4.1-mini` |

[.env.example](../.env.example) 只保存空占位。不要把密钥写进公开仓库、聊天、报告、浏览器或启动参数。OpenAI 项目应属于已领取赠额的组织，先查[组织账单](https://platform.openai.com/settings/organization/billing/overview)。[赠额规则](https://help.openai.com/en/articles/20001626-api-credits-benefit-for-eligible-chatgpt-subscriptions)说明了赠额和已购余额的使用顺序。代码不查询余额，也不自动充值。

**在 GitHub 上**　以后要试跑时，在仓库 Settings 的 Environments 中创建 `graphmind-eval`，将两把 Key 作为同名 Environment secrets 添加。建议仅允许 `feature/graphmind-domain-pilot` 使用该环境。保存密钥不会启动实验。[工作流](../.github/workflows/graphmind-smoke.yml)只在该分支单独修改 `evaluation/cloud_run.txt` 且提交标题以 `eval(graphmind): smoke` 开头时试跑。触发文件只写批次号，不写凭据。首轮最多 16 次请求，日志可公开查看，实验仅使用固定的虚构问句和公开条文。

**在终端中**　3.0 直接读取进程环境变量。若在 Bash 中手工临时输入，可用下面的隐藏输入方式，不会把密钥内容写入命令历史。关掉终端或执行 `unset OPENAI_API_KEY SILICONFLOW_API_KEY` 即可清除当前会话变量。使用自己的 .env 管理工具时，请只导入上表中的变量。旧版的模型名和自定义网关不参与本实验。

```bash
read -rs -p 'SiliconFlow key: ' SILICONFLOW_API_KEY && echo
read -rs -p 'OpenAI key: ' OPENAI_API_KEY && echo
export SILICONFLOW_API_KEY OPENAI_API_KEY
```

## 复现离线结果

```bash
python3 -S -m evaluation.intent_comparison
python3 -S -m evaluation.model_comparison --limit 40
```

- [口语题](../evaluation/intent_comparison.py)覆盖合同、加班、年假、工伤四类，各 4 道，另有 8 道应拒识的输入。[规则报告](../evaluation/intent_results.json)共答对 13/24，单主题 5/16，拒识 8/8。应拒识的题包括多个主题、域外问题、上下文不足和指令干扰。规则没有识别出主题时计为拒识。
- [法条题](../evaluation/labor_holdout.json)采用 40 道模拟自然问句。稀疏向量首位命中 21 题，前三命中 25 题。等权融合首位命中 19 题，前三命中 26 题。模型只看前三条的标题与每条前 500 字，目标法条未入选时无法补回。默认两题 H08 与 H26 刻意各取一个增益和损失案例，只用于连通性检查。

## 后续联网试跑

下列命令会发送请求并可能计费。先用小样本，确认模型、服务权限和预算。两个脚本默认对比两家，也可追加 `--provider siliconflow` 或 `--provider openai`。指定未使用过的 JSON 路径以保留每批结果。

```bash
python3 -S -m evaluation.intent_comparison --live --limit 4 --output output/intent-01.json
python3 -S -m evaluation.model_comparison --live --limit 2 --output output/ranking-01.json
```

首轮每家 4 个问法请求和 4 个选条请求。全量将题数分别改为 24 与 40，按本次快照两家共 192 次请求，其中 8 组空候选各跳过两家请求。没有隐式重试或付费模型切换。缺少已选服务的 Key 会在首个请求前停止。服务异常导致该模型本批成绩留空，查错误码后另开新批次。结果只记录受限选项、返回模型名、耗时和服务提供的 token 数，不写入模型自由文本。

问法实验分别报告全部题目和界面允许建议的子集，非法输出计错。选条实验按向量和等权融合分别比较首位命中变化，输出 0 表示放弃，空候选、放弃与越界均按未命中处理。两项实验都不衡量法律建议准确率。

## MVP 中怎样使用

```bash
python3 -S -m graphmind defense --cloud siliconflow
# 或者另选一家
python3 -S -m graphmind defense --cloud openai
```

在「自由提问」输入虚构问题。普通发送仍在本机处理。右侧按钮会说明发送范围，点击后才向所选服务发出一次请求。

- 问法建议仅发送最近一句与固定选项。选项需要用户确认才开启新对话，模型不填入案情。
- 首轮选条仅发送本句与服务器检索到的公开候选。模型只能回传编号，不能改写答复或替换已核对的引用。后续轮次可能依赖上下文，关闭单句选条入口。
- 不加 `--cloud` 保持离线。导出 HTML 排除模型调用。若服务异常，原有问答仍可用。

[服务适配器](../graphmind/cloud.py)负责认证、请求和错误处理。[问法分类](../graphmind/rephrase.py)与[候选选取](../graphmind/selection.py)只操作传入选项。劳动领域词表、题目和标签分别保留在领域模块与评测脚本中。
