"""Summarize token usage and estimated cost from OpenAI Batch output."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

TOKENS_PER_MILLION = Decimal("1000000")
BATCH_PRICE_FACTOR = Decimal("0.5")
PRICING_REFERENCE_DATE = "2026-12-16"
PRICING_SOURCES = {
    model: f"https://developers.openai.com/api/docs/models/{model}"
    for model in (
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
    )
}


@dataclass(frozen=True)
class TokenPrices:
    """Standard API token prices in USD per million tokens."""

    input: Decimal
    cached_input: Decimal
    output: Decimal
    cache_write_multiplier: Decimal = Decimal("1.25")


MODEL_PRICES: dict[str, TokenPrices] = {
    "gpt-5.6-sol": TokenPrices(
        input=Decimal("5.00"),
        cached_input=Decimal("0.50"),
        output=Decimal("30.00"),
    ),
    "gpt-5.6-terra": TokenPrices(
        input=Decimal("2.50"),
        cached_input=Decimal("0.25"),
        output=Decimal("15.00"),
    ),
    "gpt-5.6-luna": TokenPrices(
        input=Decimal("1.00"),
        cached_input=Decimal("0.10"),
        output=Decimal("6.00"),
    ),
    "gpt-6.2-sol": TokenPrices(
        input=Decimal("2.00"),
        cached_input=Decimal("0.10"),
        output=Decimal("10.00"),
    ),
    "gpt-6.1-terra": TokenPrices(
        input=Decimal("1.00"),
        cached_input=Decimal("0.05"),
        output=Decimal("5.00"),
    ),
    "gpt-6-luna": TokenPrices(
        input=Decimal("0.10"),
        cached_input=Decimal("0.01"),
        output=Decimal("0.50"),
    ),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Summarize OpenAI Batch token usage and estimated cost."
    )
    parser.add_argument(
        "batch_output",
        type=Path,
        help="Path to batch_output.jsonl or its containing Batch directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Summary JSON path; defaults to cost_summary.json beside the input.",
    )
    return parser.parse_args()


def resolve_batch_output_path(path: Path) -> Path:
    """Resolve a Batch directory or JSONL argument to its output file."""
    batch_output_path = path / "batch_output.jsonl" if path.is_dir() else path
    if not batch_output_path.is_file():
        raise FileNotFoundError(f"Batch output not found: {batch_output_path}")
    return batch_output_path


def _usd(token_count: int, price_per_million: Decimal) -> Decimal:
    return Decimal(token_count) * price_per_million / TOKENS_PER_MILLION


def summarize_batch_cost(batch_output_path: Path) -> dict[str, Any]:
    """Aggregate Batch usage and calculate its estimated token cost."""
    request_count = 0
    priced_request_count = 0
    http_statuses: Counter[str] = Counter()
    response_statuses: Counter[str] = Counter()
    model_tokens: dict[str, Counter[str]] = {}

    with batch_output_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            request_count += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            response = row.get("response") or {}
            http_statuses[str(response.get("status_code", "missing"))] += 1
            body = response.get("body") or {}
            response_statuses[str(body.get("status", "missing"))] += 1
            usage = body.get("usage")
            if not isinstance(usage, dict):
                continue

            model = body.get("model")
            if model not in MODEL_PRICES:
                raise ValueError(f"Unsupported model on line {line_number}: {model}")
            priced_request_count += 1
            tokens = model_tokens.setdefault(str(model), Counter())
            input_details = usage.get("input_tokens_details") or {}
            output_details = usage.get("output_tokens_details") or {}
            tokens["input"] += int(usage.get("input_tokens", 0))
            tokens["cached_input"] += int(input_details.get("cached_tokens", 0))
            tokens["cache_write"] += int(input_details.get("cache_write_tokens", 0))
            tokens["output"] += int(usage.get("output_tokens", 0))
            tokens["reasoning"] += int(output_details.get("reasoning_tokens", 0))

    total_standard_cost = Decimal("0")
    model_summaries: dict[str, dict[str, Any]] = {}
    for model, tokens in sorted(model_tokens.items()):
        regular_input = tokens["input"] - tokens["cached_input"] - tokens["cache_write"]
        if regular_input < 0:
            raise ValueError(f"Input token details exceed total input for {model}")
        if tokens["reasoning"] > tokens["output"]:
            raise ValueError(f"Reasoning tokens exceed output tokens for {model}")

        prices = MODEL_PRICES[model]
        input_cost = _usd(regular_input, prices.input)
        cached_input_cost = _usd(tokens["cached_input"], prices.cached_input)
        cache_write_cost = _usd(
            tokens["cache_write"], prices.input * prices.cache_write_multiplier
        )
        output_cost = _usd(tokens["output"], prices.output)
        standard_cost = input_cost + cached_input_cost + cache_write_cost + output_cost
        total_standard_cost += standard_cost
        model_summaries[model] = {
            "tokens": {
                "input": tokens["input"],
                "regular_input": regular_input,
                "cached_input": tokens["cached_input"],
                "cache_write": tokens["cache_write"],
                "output": tokens["output"],
                "reasoning_included_in_output": tokens["reasoning"],
            },
            "standard_cost_usd": float(standard_cost),
            "batch_cost_usd": float(standard_cost * BATCH_PRICE_FACTOR),
        }

    return {
        "batch_output": str(batch_output_path),
        "request_count": request_count,
        "priced_request_count": priced_request_count,
        "http_status_counts": dict(sorted(http_statuses.items())),
        "response_status_counts": dict(sorted(response_statuses.items())),
        "pricing": {
            "reference_date": PRICING_REFERENCE_DATE,
            "sources": PRICING_SOURCES,
            "batch_price_factor": float(BATCH_PRICE_FACTOR),
        },
        "models": model_summaries,
        "total_standard_cost_usd": float(total_standard_cost),
        "total_batch_cost_usd": float(total_standard_cost * BATCH_PRICE_FACTOR),
    }


def main(args: argparse.Namespace) -> Path:
    """Write and print one Batch cost summary."""
    batch_output_path = resolve_batch_output_path(args.batch_output)
    summary = summarize_batch_cost(batch_output_path)
    output_path = args.output or batch_output_path.with_name("cost_summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Requests: {summary['request_count']}")
    print(f"Priced requests: {summary['priced_request_count']}")
    for model, model_summary in summary["models"].items():
        tokens = model_summary["tokens"]
        print(
            f"{model}: input={tokens['input']}, output={tokens['output']}, "
            f"reasoning={tokens['reasoning_included_in_output']}"
        )
    print(f"Estimated Batch cost: ${summary['total_batch_cost_usd']:.8f}")
    print(f"Summary: {output_path}")
    return output_path


if __name__ == "__main__":
    main(parse_args())
