"""Command-line interface for the alert SQLite store."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage.database import AlertStore


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Store and report alert records in SQLite.")
    root.add_argument("--db", default="data/alerts.db", help="SQLite database path")
    commands = root.add_subparsers(dest="command", required=True)
    import_command = commands.add_parser("import")
    import_command.add_argument("--jsonl", required=True)
    list_command = commands.add_parser("list")
    list_command.add_argument("--level")
    list_command.add_argument("--group")
    list_command.add_argument("--camera")
    list_command.add_argument("--limit", type=int, default=20)
    list_command.add_argument("--offset", type=int, default=0)
    commands.add_parser("report")
    export_command = commands.add_parser("export-csv")
    export_command.add_argument("--out", required=True)
    clear_command = commands.add_parser("clear")
    clear_command.add_argument("--yes", action="store_true")
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        store = AlertStore(args.db)
        if args.command == "import":
            inserted, skipped = store.import_jsonl(args.jsonl)
            print(f"Inserted: {inserted}")
            print(f"Skipped: {skipped}")
        elif args.command == "list":
            rows = store.list_alerts(level=args.level, group=args.group, camera_name=args.camera, limit=args.limit, offset=args.offset)
            print("id | created_at | video_time_s | camera | track | group | level | score | rules | snapshot_path")
            for row in rows:
                print(f"{row['id']} | {row['created_at']} | {row['video_time_s']} | {row['camera_name']} | {row['track_id']} | {row['group']} | {row['level']} | {row['score']} | {row['rules']} | {row['snapshot_path']}")
        elif args.command == "report":
            summary = store.summary()
            for key, value in summary.items():
                print(f"{key}: {value}")
        elif args.command == "export-csv":
            print(f"Rows written: {store.export_csv(args.out)}")
        elif args.command == "clear":
            if not args.yes:
                print("Refusing to clear the database without --yes.")
                return 1
            print(f"Deleted: {store.clear()}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
