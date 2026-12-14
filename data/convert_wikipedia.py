import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from kss import split_sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        default="data/raw/korean-pretrain-wikipedia/text"
    )
    parser.add_argument(
        "--output",
        default="data/raw.jsonl"
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=20000
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    files = sorted(input_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError("Parquet files not found")

    count = 0
    skipped = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for file_path in files:
            parquet = pq.ParquetFile(file_path)

            if "text" not in parquet.schema.names:
                raise ValueError(f"'text' column missing: {file_path}")

            print(f"Processing: {file_path.name}")

            for batch in parquet.iter_batches(
                batch_size=128,
                columns=["text"]
            ):
                for text in batch.column("text").to_pylist():
                    if not isinstance(text, str) or not text.strip():
                        skipped += 1
                        continue

                    sentences = []

                    paragraphs = [
                        p.strip()
                        for p in text.splitlines()
                        if p.strip()
                    ]

                    for paragraph in paragraphs:
                        result = split_sentences(
                            paragraph,
                            backend="fast",
                            num_workers=1
                        )

                        sentences.extend(
                            s.strip()
                            for s in result
                            if s.strip()
                        )

                    if len(sentences) < 2:
                        skipped += 1
                        continue

                    document = {"sentences": sentences}

                    output.write(
                        json.dumps(document, ensure_ascii=False) + "\n"
                    )

                    count += 1

                    if count % 1000 == 0:
                        print(f"Converted: {count:,}")

                    if args.max_documents > 0 and count >= args.max_documents:
                        break

                if args.max_documents > 0 and count >= args.max_documents:
                    break

            if args.max_documents > 0 and count >= args.max_documents:
                break

    print("=" * 40)
    print(f"Converted documents: {count:,}")
    print(f"Skipped documents: {skipped:,}")
    print(f"Output: {output_path}")
    print("=" * 40)


if __name__ == "__main__":
    main()
