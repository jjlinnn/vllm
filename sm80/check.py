# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the SM80 fork's focused checks without loading model weights."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests/models/deepseek_v41/nvidia"
AMPERE = TESTS / "specialized_decode/ampere"


class Results:
    def __init__(self):
        self.collected = 0
        self.passed = 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="Run dispatch tests only")
    mode.add_argument("--collect-only", action="store_true", help="List the full suite")
    args = parser.parse_args()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.pop("PYTEST_ADDOPTS", None)

    import pytest

    import vllm

    if Path(vllm.__file__).resolve().parent != ROOT / "vllm":
        raise SystemExit("Install this checkout in editable mode before testing.")

    targets = [str(TESTS / "test_sm80_prefill.py")]
    if not args.cpu_only:
        marlin = TESTS / "test_mxfp4_marlin_padding.py"
        targets.extend(
            [
                str(AMPERE / "test_candidate_prefill.py"),
                f"{AMPERE}/test_kernels.py::test_grouped_mqa_logits",
                f"{AMPERE}/test_mhc_projection.py::test_fused_post_norm_boundary",
                f"{AMPERE}/test_mhc_projection.py::test_post_norm_guards",
                f"{marlin}::test_marlin_split_routes_preserves_indices_and_padding",
                f"{marlin}::test_marlin_split_routes_rejects_invalid_layout",
                f"{marlin}::test_marlin_split_routes_matches_stock_mxfp4",
            ]
        )
    if not (args.cpu_only or args.collect_only):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (8, 0),
            (9, 0),
        ):
            raise SystemExit("Expose one SM80 or SM90 GPU, or use --cpu-only.")
        print("Device", torch.cuda.get_device_name())

    results = Results()
    options = ["--noconftest", "-p", "no:cacheprovider", "--tb=short", "-q", "-rs"]
    if args.collect_only:
        options.append("--collect-only")
    code = pytest.main(options + targets, plugins=[results])
    if code:
        raise SystemExit(code)
    expected = 7 if args.cpu_only else 26
    if results.collected != expected:
        raise SystemExit(f"Expected {expected} cases, collected {results.collected}")
    if not args.collect_only and results.passed != expected:
        raise SystemExit(
            f"Only {results.passed}/{expected} passed. Check skipped cases."
        )


if __name__ == "__main__":
    main()
