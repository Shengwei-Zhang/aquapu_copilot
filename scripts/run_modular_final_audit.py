"""Build modular evidence packets and execute one real Pro-max rollup."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.llm.routing import create_routed_executor
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.audit_v311 import (
    append_usage,
    build_audit_packets,
    build_rollup_packet,
    deterministic_module_results,
    execute_real_audit,
)

MODULE_OUTPUT = Path("data/evaluation/final_audit_module_results.csv")
ROLLUP_OUTPUT = Path("data/evaluation/final_audit_rollup.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--force-task", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.document_id not in {
        "LIT-BF8CB545F1A3",
        "LIT-BCAE462C8926",
    }:
        raise SystemExit("Only the two pilot documents are allowed.")
    settings = Settings()
    if args.real and (
        not settings.deepseek_enable_real_api_tests
        or not settings.deepseek_api_key
    ):
        raise SystemExit("Real audit requires explicit API opt-in and key.")
    package = _load_package(settings, args.document_id)
    packets = build_audit_packets(package)
    modules = deterministic_module_results(packets)
    rollup_packet = build_rollup_packet(package, packets, modules)
    _persist_packets(packets, rollup_packet)
    _upsert_rows(
        MODULE_OUTPUT,
        [item.model_dump(mode="json") for item in modules],
        key_fields=("document_id", "audit_scope"),
    )
    if not args.real:
        return 0
    executor = create_routed_executor(settings)
    context = TaskContext(
        task_type=TaskType.FINAL_MACHINE_AUDIT,
        document_id=args.document_id,
        complexity=TaskComplexity.CRITICAL,
        risk_level=RiskLevel.CRITICAL,
        has_cross_page_context=True,
        has_cross_table_context=True,
    )
    _, rollup, call = execute_real_audit(
        executor=executor,
        context=context,
        packet=rollup_packet,
        expected_model=settings.deepseek_pro_model,
        bypass_cache=args.force_task,
        audit_scope="final_document_rollup",
    )
    append_usage([call])
    _upsert_rows(
        ROLLUP_OUTPUT,
        [rollup.model_dump(mode="json")],
        key_fields=("document_id", "audit_scope"),
    )
    print(rollup.model_dump_json())
    return 0 if call.api_status.value == "success" else 1


def _persist_packets(
    packets: list[Any],
    rollup: Any,
) -> None:
    directory = (
        Path("data/interim/unified")
        / rollup.document_id
        / "audit_packets_v311"
    )
    directory.mkdir(parents=True, exist_ok=True)
    for packet in [*packets, rollup]:
        (directory / f"{packet.audit_scope}.json").write_text(
            packet.model_dump_json(indent=2),
            encoding="utf-8",
        )


def _upsert_rows(
    path: Path,
    new_rows: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
) -> None:
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    by_key = {
        tuple(str(row.get(field)) for field in key_fields): row for row in rows
    }
    for row in new_rows:
        by_key[tuple(str(row.get(field)) for field in key_fields)] = row
    combined = list(by_key.values())
    headers = list(combined[0]) if combined else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in combined:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _load_package(settings: Settings, document_id: str) -> DocumentPackage:
    directory = settings.unified_interim_dir / document_id
    path = directory / "final_package_v311.json"
    if not path.exists():
        path = directory / "final_package_v31.json"
    return DocumentPackage.model_validate_json(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
