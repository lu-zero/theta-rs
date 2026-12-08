#!/usr/bin/env python3
"""Parity harness: upstream Theta tokenizer vs theta-cli tokenize.

Loads a safetensors state dict with safetensors+torch, keeping tensors in the
same order theta-rs uses (sorted by data offset in the safetensors header),
runs the upstream ``ThetaTokenizer`` from a Theta checkout, runs a theta-cli
tokenize command, and compares token values, mask and the three position
columns.

Example::

    scripts/tokenizer_parity.py /tmp/opencode/tiny-mlp.safetensors \
        --summary /tmp/opencode/theta-work/tokenizer-parity.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import struct
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

DEFAULT_CLI = "cargo run -q -p theta-cli -- tokenize"
DEFAULT_THETA_SRC = "/tmp/opencode/theta/src"
POSITION_NAMES = ("layer", "row", "col")


@dataclass(frozen=True)
class FieldResult:
    """Comparison outcome for one output field."""

    name: str
    mismatches: int
    compared: int
    max_abs_diff: float | None = None


@dataclass
class Comparison:
    """Everything needed to render a parity report."""

    state: Path
    argv: list[str]
    workspace: Path
    tokenizer_file: Path
    rows_upstream: int
    rows_cli: int
    width_upstream: int
    width_cli: int
    fields: list[FieldResult]

    @property
    def ok(self) -> bool:
        return (
            self.rows_upstream == self.rows_cli
            and self.width_upstream == self.width_cli
            and all(field.mismatches == 0 for field in self.fields)
        )


def read_safetensors_header(path: Path) -> dict:
    """Read the JSON header of a safetensors file without touching the payload."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: shorter than the safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        raw = handle.read(header_len)
    if len(raw) != header_len:
        raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    return header


def load_ordered_state_dict(path: Path) -> OrderedDict[str, torch.Tensor]:
    """Load a safetensors state dict in on-disk data order, as theta-rs does."""
    header = read_safetensors_header(path)
    tensors = load_file(str(path))
    entries = sorted(
        (info["data_offsets"][0], name)
        for name, info in header.items()
        if name != "__metadata__"
    )
    ordered: OrderedDict[str, torch.Tensor] = OrderedDict()
    for _, name in entries:
        if name not in tensors:
            raise KeyError(f"{path}: tensor {name!r} missing from safetensors payload")
        ordered[name] = tensors[name]
    return ordered


def load_upstream_tokenizer(theta_src: Path) -> tuple[object, Path]:
    """Import upstream ThetaTokenizer straight from its tokenizer.py file."""
    tokenizer_file = theta_src / "theta" / "tokenizer.py"
    if not tokenizer_file.is_file():
        tokenizer_file = theta_src / "src" / "theta" / "tokenizer.py"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"cannot find theta/tokenizer.py under {theta_src}")
    # Importing normally would write __pycache__ into the upstream checkout.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "theta_upstream_tokenizer", tokenizer_file
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {tokenizer_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ThetaTokenizer(), tokenizer_file


def tokenize_upstream(
    tokenizer: object, state: OrderedDict[str, torch.Tensor]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tokens, mask, positions = tokenizer.tokenize(state)
    return (
        tokens.detach().cpu().numpy().astype(np.float32, copy=False),
        mask.detach().cpu().numpy().astype(bool, copy=False),
        positions.detach().cpu().numpy().astype(np.int64, copy=False),
    )


def parse_json_output(stdout: str) -> dict:
    text = stdout.strip()
    if not text:
        raise ValueError("theta-cli produced no output")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
        for line in reversed(text.splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
        if payload is None:
            raise ValueError(f"theta-cli output is not JSON:\n{text[:2000]}")
    if not isinstance(payload, dict):
        raise ValueError("theta-cli output is not a JSON object")
    return payload


def run_theta_cli(
    command: str, state: Path, workspace: Path, timeout: float
) -> tuple[list[str], dict]:
    argv = shlex.split(command)
    if not argv:
        raise ValueError("--theta-cli command is empty")
    if "{state}" in argv:
        argv = [str(state) if arg == "{state}" else arg for arg in argv]
    else:
        argv.append(str(state))
    completed = subprocess.run(
        argv,
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"theta-cli failed with exit code {completed.returncode}: "
            f"{shlex.join(argv)}\n{completed.stderr.strip()}"
        )
    return argv, parse_json_output(completed.stdout)


def tokenize_cli(
    payload: dict,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    width = int(payload["width"])
    if width <= 0:
        raise ValueError(f"theta-cli reported non-positive width {width}")
    tokens = np.asarray(payload["tokens"], dtype=np.float32)
    mask = np.asarray(payload["mask"], dtype=bool)
    positions = np.asarray(payload["positions"], dtype=np.int64).reshape(-1, 3)
    if tokens.size % width != 0 or mask.size % width != 0:
        raise ValueError(
            f"theta-cli token/mask sizes {tokens.size}/{mask.size} "
            f"are not multiples of width {width}"
        )
    rows = tokens.size // width
    if mask.size != tokens.size:
        raise ValueError("theta-cli token and mask sizes differ")
    if positions.shape[0] != rows:
        raise ValueError(
            f"theta-cli has {positions.shape[0]} positions for {rows} token rows"
        )
    return width, tokens.reshape(rows, width), mask.reshape(rows, width), positions


def compare_tokens(upstream: np.ndarray, cli: np.ndarray) -> FieldResult:
    a = upstream.reshape(-1).astype(np.float64)
    b = cli.reshape(-1).astype(np.float64)
    compared = max(a.size, b.size)
    n = min(a.size, b.size)
    x, y = a[:n], b[:n]
    both_nan = np.isnan(x) & np.isnan(y)
    one_nan = np.isnan(x) ^ np.isnan(y)
    mismatch = ((x != y) & ~both_nan) | one_nan
    count = int(np.count_nonzero(mismatch)) + (compared - n)
    diff = np.abs(x - y)
    diff[both_nan] = 0.0
    finite = np.isfinite(diff)
    max_abs = float(diff[finite].max()) if finite.any() else 0.0
    if (one_nan | ~finite).any():
        max_abs = float("inf")
    return FieldResult("tokens", count, compared, max_abs)


def compare_mask(upstream: np.ndarray, cli: np.ndarray) -> FieldResult:
    a = upstream.reshape(-1).astype(bool)
    b = cli.reshape(-1).astype(bool)
    compared = max(a.size, b.size)
    n = min(a.size, b.size)
    count = int(np.count_nonzero(a[:n] != b[:n])) + (compared - n)
    return FieldResult("mask", count, compared)


def compare_positions(
    upstream: np.ndarray, cli: np.ndarray
) -> list[FieldResult]:
    rows = max(upstream.shape[0], cli.shape[0])
    n = min(upstream.shape[0], cli.shape[0])
    extra = rows - n
    results = []
    for column, name in enumerate(POSITION_NAMES):
        mismatches = (
            int(np.count_nonzero(upstream[:n, column] != cli[:n, column])) + extra
        )
        results.append(FieldResult(f"positions.{name}", mismatches, rows))
    any_mismatch = (
        int(np.count_nonzero(np.any(upstream[:n] != cli[:n], axis=1))) + extra
    )
    results.append(FieldResult("positions.any", any_mismatch, rows))
    return results


def format_diff(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.9g}"


def render_markdown(comparison: Comparison) -> str:
    verdict = "PASS" if comparison.ok else "FAIL"
    lines = [
        f"# Tokenizer parity: `{comparison.state.name}`",
        "",
        f"**Result: {verdict}**",
        "",
        f"- state dict: `{comparison.state}`",
        f"- theta-cli: `{shlex.join(comparison.argv)}`",
        f"- workspace: `{comparison.workspace}`",
        f"- upstream tokenizer: `{comparison.tokenizer_file}`",
        f"- token rows: {comparison.rows_upstream} upstream / "
        f"{comparison.rows_cli} theta-cli",
        f"- token width: {comparison.width_upstream} upstream / "
        f"{comparison.width_cli} theta-cli",
        "",
        "| field | mismatches | compared | max abs diff |",
        "| --- | ---: | ---: | ---: |",
    ]
    for field in comparison.fields:
        lines.append(
            f"| {field.name} | {field.mismatches} | {field.compared} | "
            f"{format_diff(field.max_abs_diff)} |"
        )
    lines.append("")
    return "\n".join(lines)


def comparison_payload(comparison: Comparison) -> dict:
    return {
        "state": str(comparison.state),
        "theta_cli": comparison.argv,
        "workspace": str(comparison.workspace),
        "upstream_tokenizer": str(comparison.tokenizer_file),
        "ok": comparison.ok,
        "rows": {
            "upstream": comparison.rows_upstream,
            "theta_cli": comparison.rows_cli,
        },
        "width": {
            "upstream": comparison.width_upstream,
            "theta_cli": comparison.width_cli,
        },
        "fields": [
            {
                "name": field.name,
                "mismatches": field.mismatches,
                "compared": field.compared,
                "max_abs_diff": field.max_abs_diff,
            }
            for field in comparison.fields
        ],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("state", type=Path, help="safetensors state dict")
    parser.add_argument(
        "--theta-cli",
        default=DEFAULT_CLI,
        help="theta-cli command; {state} is replaced by the state dict path, "
        f"otherwise the path is appended (default: {DEFAULT_CLI!r})",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="working directory for theta-cli (default: repository root)",
    )
    parser.add_argument(
        "--theta-src",
        type=Path,
        default=Path(os.environ.get("THETA_SRC", DEFAULT_THETA_SRC)),
        help="upstream Theta src directory "
        f"(default: $THETA_SRC or {DEFAULT_THETA_SRC})",
    )
    parser.add_argument(
        "--summary", type=Path, help="write the markdown summary to this path"
    )
    parser.add_argument(
        "--json-out", type=Path, help="write machine-readable results here"
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="theta-cli timeout in seconds"
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    state = args.state.expanduser().resolve()
    if not state.is_file():
        raise FileNotFoundError(f"state dict not found: {state}")
    workspace = args.workspace.expanduser().resolve()

    tokenizer, tokenizer_file = load_upstream_tokenizer(args.theta_src)
    loaded = load_ordered_state_dict(state)
    upstream_tokens, upstream_mask, upstream_positions = tokenize_upstream(
        tokenizer, loaded
    )
    argv, payload = run_theta_cli(args.theta_cli, state, workspace, args.timeout)
    width_cli, cli_tokens, cli_mask, cli_positions = tokenize_cli(payload)

    fields = [
        compare_tokens(upstream_tokens, cli_tokens),
        compare_mask(upstream_mask, cli_mask),
        *compare_positions(upstream_positions, cli_positions),
    ]
    comparison = Comparison(
        state=state,
        argv=argv,
        workspace=workspace,
        tokenizer_file=tokenizer_file,
        rows_upstream=int(upstream_positions.shape[0]),
        rows_cli=int(cli_positions.shape[0]),
        width_upstream=int(upstream_tokens.shape[1]),
        width_cli=width_cli,
        fields=fields,
    )

    markdown = render_markdown(comparison)
    print(markdown)
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(markdown)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(comparison_payload(comparison), indent=2))
    return 0 if comparison.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
