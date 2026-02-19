#!/usr/bin/env python3
"""
Call Azure AI Language (container) PII REST endpoint using text from generated JSONL.

Examples:
  python pii_call.py --endpoint http://localhost:5000 --input out --max-kb 64
  python pii_call.py --endpoint http://localhost:5000 --input out\\synth_pii_001.jsonl --max-kb 256 --out response.json

Notes:
- max-kb is converted to max characters as: max_chars = max_kb * 1024
- Will include up to 10 documents per request (common service limit). You can change --max-docs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Dict, Any, Tuple
import requests


PII_CATEGORIES = [
    "CreditCardNumber",
    "USSocialSecurityNumber",
    "IPAddress",
    "USBankAccountNumber",
    "PassportNumber",
    "DriversLicenseNumber",
    "PLNationalID",
]


def iter_jsonl_files(input_path: Path) -> Iterable[Path]:
    if input_path.is_file():
        yield input_path
        return
    for p in sorted(input_path.glob("*.jsonl")):
        if p.is_file():
            yield p


def iter_texts_from_jsonl(files: Iterable[Path]) -> Iterable[str]:
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise RuntimeError(f"Invalid JSON in {fp} line {line_no}: {e}") from e
                text = obj.get("text")
                if isinstance(text, str) and text:
                    yield text


def build_documents(texts: Iterable[str], max_chars_total: int, max_docs: int) -> Tuple[List[Dict[str, Any]], int]:
    """
    Builds documents list, truncating/limiting total text chars across all docs.
    Returns (documents, used_chars).
    """
    docs: List[Dict[str, Any]] = []
    used = 0
    doc_id = 1

    for t in texts:
        if used >= max_chars_total:
            break
        remaining = max_chars_total - used
        snippet = t[:remaining]  # only send up to remaining characters
        if not snippet:
            break

        docs.append(
            {
                "id": str(doc_id),
                "language": "en",
                "text": snippet,
            }
        )
        used += len(snippet)
        doc_id += 1

        if len(docs) >= max_docs:
            break

    return docs, used


def call_pii_endpoint(
    endpoint: str,
    api_version: str,
    documents: List[Dict[str, Any]],
    timeout_s: int = 60,
    api_key: str | None = None,
) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + f"/language/:analyze-text?api-version={api_version}"

    payload = {
        "kind": "PiiEntityRecognition",
        "parameters": {
            "modelVersion": "latest",
            "piiCategories": PII_CATEGORIES,
        },
        "analysisInput": {
            "documents": documents
        },
    }

    headers = {"Content-Type": "application/json"}
    # If your container requires a key, pass it via --api-key
    if api_key:
        headers["Ocp-Apim-Subscription-Key"] = api_key

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    # Raise on HTTP errors with readable body
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}") from e

    # Response is JSON
    return resp.json()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Send generated JSONL 'text' to PII REST endpoint with KB-based char limit.")
    p.add_argument("--endpoint", required=True, help="Docker container endpoint, e.g. http://localhost:5000")
    p.add_argument("--input", required=True, help="Path to JSONL file or directory containing JSONL files")
    p.add_argument("--max-kb", type=int, required=True, help="Max characters to send = max_kb * 1024")
    p.add_argument("--api-version", default="2025-11-15-preview", help="API version query string value")
    p.add_argument("--max-docs", type=int, default=10, help="Max documents per request (default 10)")
    p.add_argument("--timeout", type=int, default=60, help="Request timeout seconds")
    p.add_argument("--api-key", default=None, help="Optional Ocp-Apim-Subscription-Key if your container requires it")
    p.add_argument("--out", default=None, help="Optional output file to write JSON response")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    files = list(iter_jsonl_files(input_path))
    if not files:
        raise SystemExit(f"No .jsonl files found at: {input_path}")

    max_chars = int(args.max_kb) * 1024
    texts = iter_texts_from_jsonl(files)
    documents, used_chars = build_documents(texts, max_chars_total=max_chars, max_docs=args.max_docs)

    if not documents:
        raise SystemExit("No documents built (no 'text' fields found or max-kb was too small).")

    result = call_pii_endpoint(
        endpoint=args.endpoint,
        api_version=args.api_version,
        documents=documents,
        timeout_s=args.timeout,
        api_key=args.api_key,
    )

    pretty = json.dumps(result, indent=2, ensure_ascii=False)
    print(f"Sent chars: {used_chars} (limit {max_chars}) | docs: {len(documents)}")
    print(pretty)

    if args.out:
        Path(args.out).write_text(pretty, encoding="utf-8")
        print(f"Wrote response to: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
