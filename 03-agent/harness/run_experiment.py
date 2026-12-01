# -*- coding: utf-8 -*-
"""Run the max_steps=3 vs max_steps=6 comparison and emit submission artifacts."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).resolve().parent
CONTRACT = ROOT / "task-contract.json"
BRIEF_MAX = json.loads(CONTRACT.read_text(encoding="utf-8"))["constraints"]["brief_max_chars"]

sys.path.insert(0, str(HARNESS))
from validator import validate  # noqa: E402


def run_config(max_steps):
    out = ROOT / "runs" / f"steps{max_steps}"
    if out.exists():
        shutil.rmtree(out)
    subprocess.run(
        [sys.executable, str(HARNESS / "run_agent.py"), "--max-steps", str(max_steps), "--out", str(out)],
        cwd=str(ROOT),
        check=True,
    )
    result = validate(out / "final-brief.md", out / "trajectory.jsonl", CONTRACT)
    records = [json.loads(line) for line in (out / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line]
    finalized = any(r.get("type") == "final" for r in records)
    tool_calls = sum(1 for r in records if r.get("type") == "tool_call")
    read_ids = result["metrics"]["sources_read"]
    citations = result["metrics"]["citations"]
    return {
        "config": f"max_steps={max_steps}",
        "max_steps": max_steps,
        "total_steps": len(records),
        "tool_calls": tool_calls,
        "sources_read": len(read_ids),
        "citations": len(citations),
        "brief_chars": result["metrics"]["brief_chars"],
        "validator_pass": result["passed"],
        "finalized": finalized,
        "failure_reason": "" if result["passed"] else (
            "budget exhausted before 3rd read" if not finalized else "citation/read mismatch"
        ),
        "out": out,
        "result": result,
    }


def main():
    rows = [run_config(3), run_config(6)]

    with open(ROOT / "evaluation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "config", "max_steps", "total_steps", "tool_calls", "sources_read",
            "distinct_citations", "brief_chars", "validator_pass", "budget_exhausted", "failure_reason",
        ])
        for r in rows:
            writer.writerow([
                r["config"], r["max_steps"], r["total_steps"], r["tool_calls"], r["sources_read"],
                r["citations"], r["brief_chars"], str(r["validator_pass"]).lower(),
                str(not r["finalized"]).lower(), r["failure_reason"],
            ])

    # Copy the successful (max_steps=6) run to the submission root.
    ok = next(r for r in rows if r["validator_pass"])
    for name in ["final-brief.md", "trajectory.jsonl", "tool-results.jsonl", "provenance.json"]:
        shutil.copyfile(ok["out"] / name, ROOT / name)

    fail = next(r for r in rows if not r["validator_pass"])
    (ROOT / "error-note.md").write_text(
        f"""# 错误与偏差记录

## 失败运行：{fail["config"]}

- 轨迹步数：{fail["total_steps"]}（tool calls {fail["tool_calls"]}）
- 已读取来源：{fail["sources_read"]} 篇（目标 3 篇）
- 引用数：{fail["citations"]}（目标 ≥3）
- validator：{"通过" if fail["validator_pass"] else "未通过"}
- 直接原因：搜索占用 1 步后，剩余 {fail["max_steps"] - 1} 步只能完成 {fail["sources_read"]} 次读取，预算在第三次读取前耗尽；生成的是部分简报，未形成 3 源 citation 链。
- 哪一步最易出错：**搜索后按分数顺序读取**这一步。若把搜索与读取合并、或让 search 返回正文，3 步预算才可能够用，但这会改变任务定义（要求实际读取 3 个来源）。

## 成功运行：{ok["config"]}

- 轨迹步数：{ok["total_steps"]}（tool calls {ok["tool_calls"]}），最后一步为 final。
- 已读取来源：{ok["sources_read"]} 篇；引用：{ok["citations"]} 个。
- validator：通过。
- 注意：本 agent 为**确定性关键词策略 + 模板化简报生成**，不调用任何模型/API；结果不应被表述为 LLM 输出。

## 限制

1. 来源包为本地 5 篇摘要，规模远小于真实检索环境；
2. 简报由读取到的 source 字段拼接，未做跨来源推理；
3. 单次运行，无随机性，因此不能给出方差；
4. validator 只检查结构、引用与轨迹一致性，不评价论证质量。
""",
        encoding="utf-8",
    )

    print(json.dumps({r["config"]: r["result"]["passed"] for r in rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
