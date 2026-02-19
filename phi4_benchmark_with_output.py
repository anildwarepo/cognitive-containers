#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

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

_tls = threading.local()

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_code_fences(s: str) -> str:
    return _JSON_FENCE_RE.sub("", s.strip())


def _extract_json_object(s: str) -> str:
    s = _strip_code_fences(s)
    first = s.find("{")
    last = s.rfind("}")
    if first == -1 or last == -1 or last <= first:
        raise ValueError("No JSON object found in model output")
    return s[first : last + 1]


def _lenient_parse_obj(s: str) -> dict:
    """
    Tries strict JSON first, then common repairs, then Python-literal fallback.
    This handles: single quotes, trailing commas, and minor JSON-ish outputs.
    """
    raw = _extract_json_object(s)

    # 1) strict JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 2) remove trailing commas like: {...,} or [...,]
    repaired = re.sub(r",\s*([}\]])", r"\1", raw)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # 3) Python literal fallback (handles single quotes)
    # Convert JSON literals to Python
    pyish = (
        repaired.replace(": null", ": None")
        .replace(": true", ": True")
        .replace(": false", ": False")
    )
    try:
        obj = ast.literal_eval(pyish)
    except Exception as e:
        raise ValueError(f"Unable to parse model output as JSON or python-literal: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError(f"Parsed object is not a dict: {type(obj)}")
    return obj


def get_session() -> requests.Session:
    """Thread-local requests Session to reuse HTTP connections per thread."""
    sess = getattr(_tls, "sess", None)
    if sess is None:
        sess = requests.Session()
        _tls.sess = sess
    return sess


# -------------------------
# Docker inspect helpers (optional)
# -------------------------
def docker_limits(container: str) -> Tuple[str, str]:
    if shutil.which("docker") is None:
        return "n/a (docker not found)", "n/a (docker not found)"

    p = subprocess.run(["docker", "inspect", container], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        return "n/a (inspect failed)", f"n/a ({p.stderr.strip() or 'inspect failed'})"

    arr = json.loads(p.stdout)
    if not arr:
        return "n/a", "n/a"

    info = arr[0]
    hc = info.get("HostConfig", {}) or {}

    mem_bytes = int(hc.get("Memory") or 0)

    nano = int(hc.get("NanoCpus") or 0)
    if nano > 0:
        cpus = nano / 1_000_000_000
    else:
        quota = int(hc.get("CpuQuota") or 0)
        period = int(hc.get("CpuPeriod") or 0) or 100000
        cpus = (quota / period) if quota > 0 else 0.0

    def fmt_mem(b: int) -> str:
        if b <= 0:
            return "unlimited"
        gib = b / (1024**3)
        if abs(gib - round(gib)) < 1e-9:
            return f"{int(round(gib))}g"
        return f"{gib:.2f}GiB"

    def fmt_cpus(c: float) -> str:
        if c <= 0:
            return "unlimited"
        if abs(c - round(c)) < 1e-9:
            return str(int(round(c)))
        return f"{c:.2f}"

    return fmt_mem(mem_bytes), fmt_cpus(cpus)


# -------------------------
# IO + parsing
# -------------------------
def iter_jsonl_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted([p for p in input_path.glob("*.jsonl") if p.is_file()])


@dataclass
class TextItem:
    file_index: int
    file_path: Path
    text: str


def iter_text_items(files: List[Path]) -> Iterator[TextItem]:
    for fi, fp in enumerate(files):
        with fp.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise RuntimeError(f"Invalid JSON in {fp} line {line_no}: {e}") from e
                t = obj.get("text")
                if isinstance(t, str) and t:
                    yield TextItem(file_index=fi, file_path=fp, text=t)


# -------------------------
# Document builder
# -------------------------
def build_documents_per_doc_limit(
    source_iter: Iterator[TextItem],
    per_doc_chars_requested: int,
    per_doc_chars_service_max: int,
    docs_per_request: int,
    doc_id_start: int,
    carry: Optional[TextItem],
    pending: Optional[TextItem],
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int, Optional[TextItem], Optional[TextItem], int]:
    """
    Build up to docs_per_request documents for ONE HTTP payload.
    Each document length <= min(per_doc_chars_requested, per_doc_chars_service_max).
    Keeps each document sourced from ONE file (for file metrics).
    """
    print(
        f"[debug] doc_id_start: {doc_id_start} documents with per-doc limit "
        f"{per_doc_chars_requested} chars (cap {per_doc_chars_service_max})"
    )
    per_doc_chars_effective = min(per_doc_chars_requested, per_doc_chars_service_max)

    documents: List[Dict[str, Any]] = []
    docid_to_fileindex: Dict[str, int] = {}
    next_doc_id = doc_id_start
    total_chars_used = 0

    def start_item() -> Optional[TextItem]:
        nonlocal carry, pending
        if carry is not None:
            it = carry
            carry = None
            return it
        if pending is not None:
            it = pending
            pending = None
            return it
        try:
            return next(source_iter)
        except StopIteration:
            return None

    for _ in range(docs_per_request):
        item = start_item()
        if item is None:
            break

        file_index = item.file_index
        parts: List[str] = []
        used = 0
        cur = item

        while used < per_doc_chars_effective:
            remaining = per_doc_chars_effective - used
            if parts:
                if remaining <= 1:
                    break
                remaining -= 1  # reserve newline

            take = cur.text[:remaining]
            if take:
                parts.append(take)
                used += len(take) + (1 if len(parts) > 1 else 0)  # include newline cost

            leftover = cur.text[remaining:]
            if leftover:
                carry = TextItem(cur.file_index, cur.file_path, leftover)
                break

            try:
                nxt = next(source_iter)
            except StopIteration:
                break

            if nxt.file_index != file_index:
                pending = nxt
                break

            cur = nxt

        if not parts:
            continue

        doc_text = "\n".join(parts)[:per_doc_chars_effective]

        did = str(next_doc_id)
        next_doc_id += 1
        documents.append({"id": did, "language": "en", "text": doc_text})
        docid_to_fileindex[did] = file_index
        total_chars_used += len(doc_text)

    return documents, docid_to_fileindex, next_doc_id, carry, pending, total_chars_used


# -------------------------
# Phi-4 call + response parsing
# -------------------------
def _phi_chat_completions_url(endpoint: str) -> str:
    ep = endpoint.rstrip("/")
    if ep.endswith("/v1/chat/completions"):
        return ep
    return ep + "/v1/chat/completions"


def call_phi4_pii(
    endpoint: str,
    model: str,
    documents: List[Dict[str, Any]],
    api_key: Optional[str],
    timeout_s: int,
    verbose: bool,
    max_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    """
    Calls an OpenAI-compatible /v1/chat/completions endpoint and asks it to extract
    PII entities (category + matched value) for each document.

    Expected JSON output (no extra keys):
    {
      "documents": [{"id":"1","entities":[{"category":"IPAddress","value":"1.2.3.4"}]}],
      "errors": [{"id":"1","error":"..."}]
    }
    """
    url = _phi_chat_completions_url(endpoint)

    instruction = (
        "You are a PII detection engine.\n"
        "Return ONLY valid JSON (double quotes). No prose, no markdown, no code fences.\n\n"
        f"PII categories: {', '.join(PII_CATEGORIES)}\n\n"
        "Output schema (NO extra keys):\n"
        "{\n"
        '  "documents": [\n'
        '    {"id": "string", "entities": [{"category": "CreditCardNumber", "value": "string"}]}\n'
        "  ],\n"
        '  "errors": [{"id": "string", "error": "string"}]\n'
        "}\n\n"
        "Rules:\n"
        "- For each DOC id, detect PII and return the matched value exactly as it appears.\n"
        "- If no PII for a doc: entities=[]\n"
        "- Only include categories from the list.\n"
        "- Avoid duplicates within the same doc.\n"
        "- Do not include any other text besides the JSON.\n"
        "- Limit to at most 20 entities per category per doc.\n"
    )

    doc_blocks: List[str] = []
    for d in documents:
        doc_blocks.append(f"--- DOC {d['id']} ---\n{d['text']}")
    user_content = "\n\n".join(doc_blocks)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": 'Return ONLY a single JSON object with keys "documents" and "errors".',
            },
            {"role": "user", "content": instruction},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    if verbose:
        lens = [len(d["text"]) for d in documents]
        print(f"[phi4] POST {url} docs={len(documents)} text_lens={lens} max_tokens={max_tokens}")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    sess = get_session()
    r = sess.post(url, headers=headers, json=payload, timeout=timeout_s)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}") from e

    raw = r.json()

    try:
        content = raw["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError(f"Unexpected response shape: {raw}")

    errors: List[Dict[str, Any]] = []
    try:
        out = _lenient_parse_obj(content)
    except Exception as e:
        for d in documents:
            errors.append({"id": str(d["id"]), "error": f"Model JSON parse error: {e}"})
        return {"results": {"documents": [], "errors": errors}}

    docs_out = out.get("documents") or []
    errs_out = out.get("errors") or []

    norm_docs: List[Dict[str, Any]] = []
    for d in docs_out:
        if not isinstance(d, dict):
            continue
        did = str(d.get("id", ""))
        if not did:
            continue

        entities_in = d.get("entities")
        by_cat_in = d.get("by_category")  # back-compat if model returns category->values
        norm_entities: List[Dict[str, str]] = []
        seen = set()

        if isinstance(entities_in, list):
            for e in entities_in:
                if not isinstance(e, dict):
                    continue
                cat = e.get("category")
                val = e.get("value")
                if cat in PII_CATEGORIES and isinstance(val, str) and val:
                    key = (cat, val)
                    if key in seen:
                        continue
                    seen.add(key)
                    norm_entities.append({"category": cat, "value": val})

        elif isinstance(by_cat_in, dict):
            for cat, vals in by_cat_in.items():
                if cat not in PII_CATEGORIES:
                    continue
                if isinstance(vals, str) and vals:
                    key = (cat, vals)
                    if key not in seen:
                        seen.add(key)
                        norm_entities.append({"category": cat, "value": vals})
                elif isinstance(vals, list):
                    for v in vals:
                        if isinstance(v, str) and v:
                            key = (cat, v)
                            if key in seen:
                                continue
                            seen.add(key)
                            norm_entities.append({"category": cat, "value": v})

        norm_docs.append({"id": did, "entities": norm_entities})

    # Ensure all input docs appear
    present = {str(d.get("id")) for d in norm_docs if isinstance(d, dict)}
    for d in documents:
        did = str(d["id"])
        if did not in present:
            norm_docs.append({"id": did, "entities": []})

    errors_out: List[Dict[str, Any]] = []
    for e in errs_out:
        if isinstance(e, dict):
            errors_out.append(e)
        else:
            errors_out.append({"id": "", "error": str(e)})

    return {"results": {"documents": norm_docs, "errors": errors_out}}


def extract_entities_and_errors(resp: Dict[str, Any]) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    results = resp.get("results") or resp.get("result") or resp or {}
    docs = results.get("documents") or []
    errors = results.get("errors") or []
    counts: Dict[str, int] = {}

    for d in docs:
        if not isinstance(d, dict):
            continue
        did = str(d.get("id", ""))
        if not did:
            continue
        ents = d.get("entities") or []
        counts[did] = len(ents) if isinstance(ents, list) else 0

    return counts, errors


def extract_entity_values(resp: Dict[str, Any]) -> Dict[str, List[Tuple[str, str]]]:
    """
    Returns: {doc_id: [(category, value), ...], ...}
    """
    results = resp.get("results") or resp.get("result") or resp or {}
    docs = results.get("documents") or []
    out: Dict[str, List[Tuple[str, str]]] = {}

    for d in docs:
        if not isinstance(d, dict):
            continue
        did = str(d.get("id", ""))
        if not did:
            continue

        pairs: List[Tuple[str, str]] = []
        ents = d.get("entities")

        if isinstance(ents, list):
            for e in ents:
                if not isinstance(e, dict):
                    continue
                cat = e.get("category")
                val = e.get("value")
                if cat in PII_CATEGORIES and isinstance(val, str) and val:
                    pairs.append((cat, val))
        else:
            by_cat = d.get("by_category")
            if isinstance(by_cat, dict):
                for cat, vals in by_cat.items():
                    if cat not in PII_CATEGORIES:
                        continue
                    if isinstance(vals, str) and vals:
                        pairs.append((cat, vals))
                    elif isinstance(vals, list):
                        for v in vals:
                            if isinstance(v, str) and v:
                                pairs.append((cat, v))

        out[did] = pairs

    return out


# -------------------------
# Pretty table
# -------------------------
def human_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            return f"{x:.2f} {u}"
        x /= 1024.0
    return f"{x:.2f} TiB"


def print_kv_table(rows: List[Tuple[str, str]], title: str) -> None:
    key_w = max(len(k) for k, _ in rows + [("Metric", "")])
    val_w = max(len(v) for _, v in rows + [("", "Value")])
    sep = f"+-{'-'*key_w}-+-{'-'*val_w}-+"
    print(f"\n{title}")
    print(sep)
    print(f"| {'Metric'.ljust(key_w)} | {'Value'.ljust(val_w)} |")
    print(sep)
    for k, v in rows:
        print(f"| {k.ljust(key_w)} | {v.ljust(val_w)} |")
    print(sep)
    print()


# -------------------------
# CLI + main
# -------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--endpoint",
        required=True,
        help="Phi server base URL (e.g. http://127.0.0.1:8000) or full /v1/chat/completions URL",
    )
    p.add_argument("--input", required=True)

    # Kept for compatibility; no longer used for Phi:
    p.add_argument("--api-version", default="unused", help="(unused)")

    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--api-key", default=None, help="Optional Bearer token for OpenAI-compatible servers")

    # Phi model settings
    p.add_argument("--model", default="microsoft/phi-4")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)

    # Your semantics:
    p.add_argument("--chunk-kb", type=int, default=64, help="Max size per DOCUMENT ~= chunk_kb * 1024 chars")
    p.add_argument("--max-requests", type=int, default=1, help="Number of documents in documents[] per HTTP payload")

    # How many HTTP requests to send
    p.add_argument(
        "--max-http-requests",
        type=int,
        default=1,
        help="How many HTTP requests to send (0 = until input exhausted)",
    )
    p.add_argument("--warmup-http-requests", type=int, default=0, help="Warmup HTTP requests excluded from throughput")

    p.add_argument("--parallelism", type=int, default=1, help="Max number of concurrent HTTP requests")

    # Safety cap: now means "max chars we will put into one LLM doc chunk"
    p.add_argument("--max-doc-chars", type=int, default=125000, help="Per-document safety cap in chars")

    p.add_argument("--docker-container", default="", help="Container name/id to auto-detect CPU/memory limits")
    p.add_argument("--verbose", action="store_true", help="Print request summaries (doc sizes)")

    # NEW: store outputs
    p.add_argument(
        "--store-output",
        action="store_true",
        help="If set, save detected PII values to a local file after the run completes",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.parallelism < 1:
        raise SystemExit("--parallelism must be >= 1")
    if args.max_requests < 1:
        raise SystemExit("--max-requests must be >= 1")

    files = iter_jsonl_files(Path(args.input))
    if not files:
        raise SystemExit(f"No .jsonl files found at: {args.input}")

    mem_display, cpu_display = "unknown", "unknown"
    if args.docker_container:
        mem_display, cpu_display = docker_limits(args.docker_container)

    per_doc_chars_requested = int(args.chunk_kb) * 1024
    per_doc_chars_effective = min(per_doc_chars_requested, int(args.max_doc_chars))
    docs_per_payload = int(args.max_requests)

    max_http = int(args.max_http_requests)
    warmup_http = max(0, int(args.warmup_http_requests))

    total_files = len(files)
    file_touched = [False] * total_files
    file_has_pii = [False] * total_files

    # NEW: accumulate outputs if requested
    stored_lines: List[str] = []

    # Overall counters (all requests, including warmup)
    http_sent_total = 0
    docs_sent_total = 0
    bytes_sent_total = 0
    matches_total = 0
    errors_total = 0
    first_error_msg = ""

    # Measured counters (exclude warmup)
    http_sent_measured = 0
    docs_sent_measured = 0
    bytes_sent_measured = 0
    chars_sent_measured = 0
    t_measured_start: Optional[float] = None
    t_measured_end: Optional[float] = None

    src_iter = iter_text_items(files)
    carry: Optional[TextItem] = None
    pending: Optional[TextItem] = None
    next_doc_id = 1

    def should_stop_submitting() -> bool:
        # If max_http == 0, run until input exhausted
        return (max_http != 0) and (http_sent_total >= max_http + warmup_http)

    start_wall = time.perf_counter()

    inflight: List[Tuple[Any, Dict[str, int], bool, int, int]] = []
    input_exhausted = False

    with ThreadPoolExecutor(max_workers=args.parallelism) as pool:
        while True:
            # submit until parallelism full
            while (not input_exhausted) and (len(inflight) < args.parallelism) and (not should_stop_submitting()):
                documents, docid_to_fileindex, next_doc_id, carry, pending, chars_used = build_documents_per_doc_limit(
                    source_iter=src_iter,
                    per_doc_chars_requested=per_doc_chars_requested,
                    per_doc_chars_service_max=int(args.max_doc_chars),
                    docs_per_request=docs_per_payload,
                    doc_id_start=next_doc_id,
                    carry=carry,
                    pending=pending,
                )
                if not documents:
                    input_exhausted = True
                    break

                is_warmup = http_sent_total < warmup_http

                # mark measured window start at first non-warmup submission
                if (not is_warmup) and t_measured_start is None:
                    t_measured_start = time.perf_counter()

                # precompute payload bytes (text only) - keeps your original semantics
                payload_bytes = sum(len(d["text"].encode("utf-8")) for d in documents)

                # update sent totals immediately (submitted)
                http_sent_total += 1
                docs_sent_total += len(documents)
                bytes_sent_total += payload_bytes

                # touched files
                for fi in docid_to_fileindex.values():
                    file_touched[fi] = True

                fut = pool.submit(
                    call_phi4_pii,
                    endpoint=args.endpoint,
                    model=args.model,
                    documents=documents,
                    api_key=args.api_key,
                    timeout_s=args.timeout,
                    verbose=args.verbose,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                inflight.append((fut, docid_to_fileindex, is_warmup, payload_bytes, chars_used))

            if not inflight:
                break

            done, _ = wait([x[0] for x in inflight], return_when=FIRST_COMPLETED)

            new_inflight: List[Tuple[Any, Dict[str, int], bool, int, int]] = []
            for fut, mapping, is_warmup, payload_bytes, chars_used in inflight:
                if fut in done:
                    resp = fut.result()
                    counts, errors = extract_entities_and_errors(resp)
                    values_map = extract_entity_values(resp)

                    errors_total += len(errors)
                    if errors and not first_error_msg:
                        first_error_msg = str(errors[0].get("error", errors[0]))

                    # entity counts
                    for did, cnt in counts.items():
                        matches_total += cnt
                        if cnt > 0:
                            fi = mapping.get(did)
                            if fi is not None:
                                file_has_pii[fi] = True

                    # NEW: store lines requested
                    if args.store_output:
                        for did, pairs in values_map.items():
                            fi = mapping.get(did)
                            if fi is None:
                                continue
                            fname = files[fi].name
                            for cat, val in pairs:
                                stored_lines.append(f"filename:{fname}, {cat}: {val}")

                    # measured window accounting
                    if not is_warmup:
                        http_sent_measured += 1
                        docs_sent_measured += len(mapping)
                        bytes_sent_measured += payload_bytes
                        chars_sent_measured += chars_used
                        t_measured_end = time.perf_counter()
                else:
                    new_inflight.append((fut, mapping, is_warmup, payload_bytes, chars_used))

            inflight = new_inflight

            # stop once we’ve submitted everything and all in-flight is drained
            if input_exhausted or should_stop_submitting():
                if not inflight:
                    break

    end_wall = time.perf_counter()

    # NEW: write outputs once at end
    if args.store_output:
        # de-dupe (keep first occurrence order)
        stored_lines = list(dict.fromkeys(stored_lines))
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = Path(f"pii_llm_responses_{ts}.txt")
        out_path.write_text(("\n".join(stored_lines) + ("\n" if stored_lines else "")), encoding="utf-8")
        print(f"\n[store-output] wrote {len(stored_lines)} lines to {out_path}")

    # measured duration
    if t_measured_start is None or t_measured_end is None or t_measured_end <= t_measured_start:
        measured_s = 0.0
    else:
        measured_s = t_measured_end - t_measured_start

    throughput_mib_s = (bytes_sent_measured / (1024 * 1024)) / measured_s if measured_s > 0 else 0.0

    rows = [
        ("PII container Memory", mem_display),
        ("PII container CPUs", cpu_display),
        ("Parallelism (concurrent HTTP)", str(args.parallelism)),
        ("Docs per payload (batched into 1 LLM call)", str(docs_per_payload)),
        ("Per-doc limit (requested)", f"{per_doc_chars_requested} chars ({args.chunk_kb} KiB)"),
        ("Per-doc limit (effective)", f"{per_doc_chars_effective} chars (cap {args.max_doc_chars})"),
        ("Model", args.model),
        ("Max tokens", str(args.max_tokens)),
        ("Temperature", str(args.temperature)),
        ("Warmup HTTP requests", str(warmup_http)),
        ("HTTP requests sent (total)", str(http_sent_total)),
        ("HTTP requests measured", str(http_sent_measured)),
        ("Documents sent (total)", str(docs_sent_total)),
        ("Bytes sent (total)", human_bytes(bytes_sent_total)),
        ("Measured bytes sent", human_bytes(bytes_sent_measured)),
        ("Measured chars sent", str(chars_sent_measured)),
        ("Measured time", f"{measured_s:.2f} sec"),
        ("Throughput (measured MiB/s)", f"{throughput_mib_s:.6f} MiB/s"),
        ("Wall time (total)", f"{(end_wall - start_wall):.2f} sec"),
        ("Total files (input)", str(total_files)),
        ("Files touched", str(sum(1 for x in file_touched if x))),
        ("Files With Pii", str(sum(1 for x in file_has_pii if x))),
        ("Total Matches", str(matches_total)),
        ("Documents errored", str(errors_total)),
        ("First error", (first_error_msg + "…") if len(first_error_msg) > 160 else first_error_msg),
    ]
    print_kv_table(rows, title="PII Benchmark Metrics (Phi-4)")


if __name__ == "__main__":
    main()
