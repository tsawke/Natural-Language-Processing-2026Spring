import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


EOT_TOKEN = "<|endoftext|>"


def make_document_text(record):
    title = (record.get("title") or "").strip()
    text = (record.get("text") or "").strip()
    parts = [part for part in [title, text] if part]
    if not parts:
        return ""
    return "\n\n".join(parts) + f"\n{EOT_TOKEN}\n"


def iter_zip_entries(zf):
    for entry in sorted(zf.infolist(), key=lambda item: item.filename):
        if entry.is_dir():
            continue
        yield entry


def extract_wikizh(zip_path, output_dir, max_files=None):
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    folder_counts = Counter()
    summary = {
        "zip_path": str(zip_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "files_processed": 0,
        "documents_written": 0,
        "characters_written": 0,
        "skipped_lines": 0,
        "malformed_json_lines": 0,
    }

    with ZipFile(zip_path) as zf:
        for file_index, entry in enumerate(iter_zip_entries(zf), start=1):
            if max_files is not None and file_index > max_files:
                break

            parts = Path(entry.filename).parts
            if len(parts) < 3:
                summary["skipped_lines"] += 1
                continue

            shard_dir = parts[-2]
            base_name = parts[-1]
            out_dir = output_dir / shard_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{base_name}.txt"

            docs_written_in_file = 0
            chars_written_in_file = 0
            lines = []

            with zf.open(entry) as raw_file:
                for raw_line in raw_file:
                    if not raw_line.strip():
                        continue
                    try:
                        record = json.loads(raw_line.decode("utf-8"))
                    except json.JSONDecodeError:
                        summary["malformed_json_lines"] += 1
                        continue

                    doc_text = make_document_text(record)
                    if not doc_text:
                        summary["skipped_lines"] += 1
                        continue

                    lines.append(doc_text)
                    docs_written_in_file += 1
                    chars_written_in_file += len(doc_text)

            out_path.write_text("".join(lines), encoding="utf-8")
            folder_counts[shard_dir] += 1
            summary["files_processed"] += 1
            summary["documents_written"] += docs_written_in_file
            summary["characters_written"] += chars_written_in_file
            print(
                f"[{summary['files_processed']:04d}] {entry.filename} -> {out_path} "
                f"({docs_written_in_file} docs)"
            )

    summary["subfolder_counts"] = dict(sorted(folder_counts.items()))
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Extract Chinese Wikipedia JSONL shards from the assignment zip file."
    )
    parser.add_argument(
        "--zip_path",
        type=str,
        default="wiki_zh_2019.zip",
        help="Path to the provided Wikipedia zip archive.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/wiki_zh_extracted",
        help="Directory to store extracted .txt shards.",
    )
    parser.add_argument(
        "--summary_output",
        type=str,
        default="a3_outputs/extraction_summary.json",
        help="Path to save extraction statistics as JSON.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional limit for smoke testing.",
    )
    args = parser.parse_args()

    summary = extract_wikizh(
        zip_path=args.zip_path,
        output_dir=args.output_dir,
        max_files=args.max_files,
    )

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved extraction summary to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
