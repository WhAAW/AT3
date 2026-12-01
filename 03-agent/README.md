# AT3 ③：用 Agent 完成离线来源整理

本目录完成 ③ 的离线任务：在来源包中检索、读取三个相关来源，生成一页含 citation 的研究简报，并通过 final-state validator。

## 快速运行

```bash
python harness/run_experiment.py
```

无需网络、API key、GPU 或第三方包；仅使用 Python 标准库。

## 目录

```text
03-agent/
├── task-contract.json          # 任务契约
├── tool-schema.json            # 两个工具的 JSON schema
├── final-brief.md              # 一页研究简报（max_steps=6）
├── trajectory.jsonl            # 工具调用轨迹
├── tool-results.jsonl         # 工具返回的完整 observation
├── evaluation.csv             # 3 vs 6 步的受控比较
├── error-note.md              # 错误与偏差记录
├── provenance.json            # 哈希、配置、可重跑信息
├── analysis.md                # 两页以内分析
├── fixtures/sources/          # 离线来源包（5 篇摘要）
├── harness/                   # agent、validator、实验脚本
└── runs/
    ├── steps3/                # 失败对照：预算在第三次读取前耗尽
    └── steps6/                # 成功运行：读取 3 源并通过 validator
```

## 受控比较

只改变 `max_steps`，任务、来源包、工具与 validator 均不变：

| 配置 | 读取来源 | 引用 | validator |
| --- | --- | --- | --- |
| max_steps=3 | 2 | 2 | 失败（预算耗尽） |
| max_steps=6 | 3 | 3 | 通过 |

## 结果

- **成功运行（max_steps=6）**：读取 S4、S5、S2 三个来源，生成 501 字的 `final-brief.md`，含 3 个不同 citation；4 次 tool calls、5 步轨迹；validator 的 8 项检查全部通过。
- **失败运行（max_steps=3）**：搜索占 1 步，剩余 2 步只能读取 2 个来源，生成 402 字的部分简报、2 个 citation；`min_sources_read` 与 `min_distinct_citations` 未通过。
- **结论**：本任务至少需要 4 次工具调用 + 1 次 final；3 步预算不足，6 步有 1 步余量。
- 简报结论：SPD-Conv 位于“表征保留”环节，对小目标有效，但通道扩张带来参数与计算代价，需与标签分配和分层评价共同使用。

## 说明

- agent 为**确定性关键词排序 + 模板化简报生成**，不调用任何模型或 API；不应表述为 LLM 输出。
- 所有工具均在本地 `fixtures/` 内执行，不访问网络。
- `provenance.json` 记录来源包、契约、schema 与 harness 的 SHA-256，便于复核。
