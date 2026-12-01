# -*- coding: utf-8 -*-
"""Deterministic offline agent for the AT3 ③ source-brief task.

The agent has two tools (search_sources, read_source) and a fixed policy:
  1. search the source package with the contract's seed query;
  2. read the top three ranked sources;
  3. generate a one-page brief with citations.

No network, API, model weights, or external packages are used. The policy is
deterministic so the trajectory is reproducible; it is not presented as an
LLM output.
"""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "fixtures" / "sources" / "sources.json"
DEFAULT_CONTRACT = ROOT / "task-contract.json"
DEFAULT_TOOL_SCHEMA = ROOT / "tool-schema.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def search_sources(query, sources, top_k=5):
    tokens = [t.lower() for t in query.split()]
    results = []
    for src in sources:
        score = 0
        tags = " ".join(src["tags"]).lower()
        title = src["title"].lower()
        body = (src["content"] + " " + " ".join(src["points"])).lower()
        for token in tokens:
            if token in tags:
                score += 3
            if token in title:
                score += 2
            if token in body:
                score += 1
        results.append({
            "id": src["id"],
            "title": src["title"],
            "score": score,
            "snippet": src["points"][0],
        })
    results.sort(key=lambda r: (-r["score"], r["id"]))
    return results[:top_k]


def read_source(source_id, sources):
    for src in sources:
        if src["id"] == source_id:
            return {
                "id": src["id"],
                "title": src["title"],
                "content": src["content"],
                "chars": len(src["content"]),
            }
    raise KeyError(f"unknown source id: {source_id}")


def compose_brief(read_ids):
    """Template-based synthesis from the sources that were actually read."""
    ids = set(read_ids)
    background = []
    if "S5" in ids:
        background.append("小目标只占数十像素，步幅卷积与池化在下采样时直接丢弃像素，是细粒度信息损失的起点[S5]。")
    if "S2" in ids:
        background.append("YOLOv10 以一致的双重标签分配实现 NMS-free 推理，将竞争焦点从后处理转向监督与结构设计[S2]。")

    mechanism = []
    if "S4" in ids:
        mechanism.append("SPD-Conv 用空间到深度重排把 2×2 邻域移入通道维，再接步幅为 1 的卷积；重排覆盖全部像素且不含可学习参数，因此下采样不丢信息[S4]。由于通道数扩张为 4 倍，工程上通常只在 P2–P4 等浅中层替换[S4]。")

    evidence = []
    if "S4" in ids:
        evidence.append("在 YOLOv10n 的 P2–P4 替换 SPDConv 后，足球类别 mAP@0.5 由 0.554 提升至 0.604，整体由 0.748 提升至 0.775，代价是参数 2.70→3.69 M、GFLOPs 8.4→10.7[S4]。")
    if "S2" in ids:
        evidence.append("其 SCDown 以深度可分离卷积实现轻量下采样，是 SPD-Conv 的主要对照[S2]。")
    if "S5" in ids:
        evidence.append("评价若只报整体 mAP，容易掩盖小目标 AP 的变化；应分层报告 AP_S 与 mAP@0.5:0.95[S5]。")

    cites = "".join(f"[{sid}]" for sid in sorted(ids))
    conclusion = f"SPD-Conv 位于“表征保留”这一环，适合与尺度感知的标签分配、分层评价共同使用{cites}。"

    text = [
        "# 研究简报：SPD-Conv 在 YOLO 系列小目标检测中的位置",
        "",
        "## 背景",
        "".join(background) if background else "（来源不足，未完成背景综述。）",
        "",
        "## 机制",
        " ".join(mechanism) if mechanism else "（尚未读取 SPD-Conv 来源。）",
        "",
        "## 证据与代价",
        "".join(evidence) if evidence else "（来源不足，未形成证据链。）",
        "",
        "## 结论",
        conclusion,
        "",
    ]
    return "\n".join(text)


def run(max_steps, out_dir, sources_path=DEFAULT_SOURCES):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    contract = load_json(DEFAULT_CONTRACT)
    sources = load_json(sources_path)["sources"]
    query = contract["seed_query"]
    top_k = 5

    trajectory = []
    tool_results = []
    read_ids = []
    search_result = None
    finalized = False

    for step in range(1, max_steps + 1):
        if search_result is None:
            search_result = search_sources(query, sources, top_k=top_k)
            trajectory.append({
                "step": step,
                "type": "tool_call",
                "tool": "search_sources",
                "arguments": {"query": query, "top_k": top_k},
                "observation": {
                    "count": len(search_result),
                    "top_ids": [r["id"] for r in search_result],
                },
            })
            tool_results.append({
                "step": step,
                "tool": "search_sources",
                "arguments": {"query": query, "top_k": top_k},
                "result": {"results": search_result},
            })
            continue

        target_ids = [r["id"] for r in search_result[:3] if r["id"] not in read_ids]
        if target_ids:
            sid = target_ids[0]
            obs = read_source(sid, sources)
            read_ids.append(sid)
            trajectory.append({
                "step": step,
                "type": "tool_call",
                "tool": "read_source",
                "arguments": {"source_id": sid},
                "observation": {"id": sid, "title": obs["title"], "chars": obs["chars"]},
            })
            tool_results.append({
                "step": step,
                "tool": "read_source",
                "arguments": {"source_id": sid},
                "result": obs,
            })
            continue

        # All three sources are read: finalize the brief.
        brief = compose_brief(read_ids)
        (out_dir / "final-brief.md").write_text(brief, encoding="utf-8")
        citations = sorted(set(re.findall(r"\[(S[0-9]+)\]", brief)))
        trajectory.append({
            "step": step,
            "type": "final",
            "artifact": "final-brief.md",
            "citations": citations,
        })
        finalized = True
        break

    if not finalized:
        # Budget exhausted: keep a partial artifact for failure analysis.
        brief = compose_brief(read_ids)
        (out_dir / "final-brief.md").write_text(brief, encoding="utf-8")

    with open(out_dir / "trajectory.jsonl", "w", encoding="utf-8") as f:
        for rec in trajectory:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(out_dir / "tool-results.jsonl", "w", encoding="utf-8") as f:
        for rec in tool_results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    provenance = {
        "run_id": out_dir.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": contract["task_id"],
        "config": {
            "max_steps": max_steps,
            "seed_query": query,
            "policy": "deterministic-keyword-policy",
            "brief_generator": "template-from-read-sources",
        },
        "network_used": False,
        "model_used": None,
        "hashes": {
            "sources_sha256": sha256(sources_path),
            "contract_sha256": sha256(DEFAULT_CONTRACT),
            "tool_schema_sha256": sha256(DEFAULT_TOOL_SCHEMA),
            "harness_sha256": sha256(__file__),
        },
        "artifacts": ["final-brief.md", "tool-results.jsonl", "trajectory.jsonl", "provenance.json"],
        "command": f"python harness/run_agent.py --max-steps {max_steps} --out {out_dir.as_posix()}",
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "out_dir": str(out_dir),
        "finalized": finalized,
        "read_ids": read_ids,
        "tool_calls": len(tool_results),
        "trajectory_steps": len(trajectory),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    summary = run(args.max_steps, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
