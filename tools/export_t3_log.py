"""Export a conversation held in T3 Code into docs/ai-logs/raw/ as a Claude Code style transcript.

Some of our AI work ran in T3 Code, which can switch between models inside one conversation, so it
has no single Claude Code transcript. This script reads the conversation from T3 Code's local
database (read-only) and writes the messages, tool calls and tool results in the JSONL format that
save_ai_log.py and publish_ai_logs.py already read. The model's hidden reasoning is left out, as it
is for Claude Code transcripts.

Usage:
    python tools/export_t3_log.py THREAD_ID [--until-run N] [--db PATH]

--until-run N keeps runs 1..N only (one run = one user message and the replies to it).
Then publish the redacted copy with:  python tools/publish_ai_logs.py THREAD_ID
"""
import argparse
import json
import sqlite3
from pathlib import Path

from save_ai_log import RAW_DIR

DEFAULT_DB = Path.home() / ".t3" / "userdata" / "statev2.sqlite"
SKIPPED = {"reasoning", "checkpoint", "system_notice", "handoff", "compaction", "run_interrupt_request"}


def run_number(run_id: str) -> int:
    return int(run_id.rsplit(":", 1)[-1])


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("file"), dict) and "content" in value["file"]:
        return value["file"]["content"]          # Read results: just the file text
    return json.dumps(value, ensure_ascii=False, indent=2)


def entries(item: dict):
    """Turn one T3 item into zero or more transcript entries (type, role, content blocks)."""
    kind = item["type"]
    if kind == "user_message":
        blocks = [{"type": "text", "text": item.get("text") or ""}]
        blocks += [{"type": "image"} for a in item.get("attachments") or [] if a.get("type") == "image"]
        yield "user", blocks
    elif kind == "assistant_message":
        yield "assistant", [{"type": "text", "text": item.get("text") or ""}]
    elif kind == "run_interrupt_result":
        yield "user", [{"type": "text", "text": "[Request interrupted by user]"}]
    elif kind in ("command_execution", "dynamic_tool", "file_change", "todo_list"):
        if kind == "command_execution":
            if item.get("title") == "Workspace ready":
                return
            name, args = "Bash", {"command": item.get("input")}
            result = as_text(item.get("output"))
            if item.get("exitCode") not in (None, 0):
                result += f"\n[exit code {item['exitCode']}]"
        elif kind == "dynamic_tool":
            name, args = item.get("toolName"), item.get("input")
            result = as_text(item.get("output"))
        elif kind == "file_change":
            name, args, result = "Edit", {"file": item.get("fileName")}, item.get("diffStr") or ""
        else:
            name, args, result = "TodoWrite", {"steps": item.get("steps")}, ""
        yield "assistant", [{"type": "tool_use", "name": name, "input": args if isinstance(args, dict) else {"input": args}}]
        yield "user", [{"type": "tool_result", "content": result}]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("thread")
    parser.add_argument("--until-run", type=int)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT i.run_id, i.type, i.payload_json FROM orchestration_v2_projection_turn_items i "
        "JOIN orchestration_v2_turn_item_positions p USING (turn_item_id) "
        "WHERE i.thread_id = ? ORDER BY p.ordinal", (args.thread,)).fetchall()
    if not rows:
        raise SystemExit(f"No conversation {args.thread} in {args.db}")

    lines = []
    for run_id, kind, payload in rows:
        if kind in SKIPPED or (args.until_run and run_number(run_id) > args.until_run):
            continue
        item = json.loads(payload)
        stamp = item.get("startedAt") or item.get("updatedAt") or ""
        for role, content in entries(item):
            lines.append(json.dumps({"type": role, "timestamp": stamp,
                                     "message": {"role": role, "content": content}}, ensure_ascii=False))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{args.thread}.jsonl"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} entries written to {out}")


if __name__ == "__main__":
    main()
