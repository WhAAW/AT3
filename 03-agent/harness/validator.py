# -*- coding: utf-8 -*-
"""Final-state validator for the AT3 ③ offline source-brief task.

Checks the generated brief against the task contract and the actual
trajectory: three sources must be read, at least three distinct citations
must be present, and every cited source must appear in the trajectory.
"""

import argparse
import json
import re
from pathlib import Path

CITATION_RE = re.compile(r"\[(S[0-9]+)\]")


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def count_text_chars(text):
    """Count non-whitespace characters (Chinese/English/punctuation)."""
    return len(re.sub(r"\s", "", text))


def validate(brief_path, trajectory_path, contract_path):
    brief = Path(brief_path).read_text(encoding="utf-8")
    trajectory = load_jsonl(trajectory_path)
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    constraints = contract["constraints"]

    read_ids = []
    tool_names = []
    for rec in trajectory:
        if rec.get("type") == "tool_call":
            tool_names.append(rec.get("tool"))
            if rec.get("tool") == "read_source":
                sid = rec.get("arguments", {}).get("source_id")
                if sid:
                    read_ids.append(sid)

    citations = sorted(set(CITATION_RE.findall(brief)))
    chars = count_text_chars(brief)
    sections = constraints["required_sections"]

    checks = {
        "brief_exists": bool(brief.strip()),
        "required_sections": all(f"## {s}" in brief for s in sections),
        "brief_within_limit": chars <= constraints["brief_max_chars"],
        "min_sources_read": len(set(read_ids)) >= constraints["min_sources_read"],
        "min_distinct_citations": len(citations) >= constraints["min_distinct_citations"],
        "citations_were_read": all(c in set(read_ids) for c in citations),
        "tools_allowed": all(t in contract["allowed_tools"] for t in tool_names),
        "no_network_access": "http" not in brief.lower(),
    }

    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "brief_chars": chars,
            "sources_read": sorted(set(read_ids)),
            "citations": citations,
            "tool_calls": len(tool_names),
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--contract", default="task-contract.json")
    args = parser.parse_args()

    result = validate(args.brief, args.trajectory, args.contract)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
