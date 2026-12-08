"""Token price table (config/pricing.yaml) and refresh from the AWS Price List API.

Prices are never guessed: a model without an entry cannot be called (fail closed).

    python -m siliconops.llm.pricing show
    python -m siliconops.llm.pricing refresh --model-id <id> --usage-match <substring>
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date

import yaml

from siliconops.settings import app_config, resolve


class PriceMissing(Exception):
    pass


@dataclass(frozen=True)
class Price:
    model_id: str
    input_per_1k: float
    output_per_1k: float
    cache_read_per_1k: float | None
    cache_write_per_1k: float | None
    source: str
    retrieved: str

    def cost(self, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
        c = input_tokens / 1000 * self.input_per_1k + output_tokens / 1000 * self.output_per_1k
        # Without a published cache price, charge cached tokens at the full input price (conservative).
        c += cache_read / 1000 * (self.cache_read_per_1k if self.cache_read_per_1k is not None else self.input_per_1k)
        c += cache_write / 1000 * (self.cache_write_per_1k if self.cache_write_per_1k is not None else self.input_per_1k)
        return c

    def ref(self) -> dict:
        return {"input_per_1k": self.input_per_1k, "output_per_1k": self.output_per_1k, "source": self.source, "retrieved": self.retrieved}


def _table() -> dict:
    return yaml.safe_load(resolve(app_config().model.pricing_file).read_text()) or {}


def price_for(model_id: str) -> Price:
    entry = (_table().get("models") or {}).get(model_id)
    if not entry:
        raise PriceMissing(f"no price for model {model_id!r} in {app_config().model.pricing_file}; refusing to call it")
    return Price(model_id, float(entry["input_per_1k"]), float(entry["output_per_1k"]),
                 entry.get("cache_read_per_1k"), entry.get("cache_write_per_1k"), entry["source"], str(entry["retrieved"]))


def _price_list_lookup(model_name: str, region: str) -> list[dict]:
    """Query the AWS Price List API (us-east-1 endpoint) for Bedrock token prices of one model."""
    import boto3

    client = boto3.client("pricing", region_name="us-east-1")
    paginator = client.get_paginator("get_products")
    rows = []
    for page in paginator.paginate(ServiceCode="AmazonBedrock", Filters=[
            {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region}]):
        for item in page["PriceList"]:
            p = json.loads(item)
            attrs = p["product"]["attributes"]
            blob = json.dumps(attrs).lower()
            if model_name.lower() not in blob:
                continue
            for term in p["terms"].get("OnDemand", {}).values():
                for dim in term["priceDimensions"].values():
                    rows.append({"usagetype": attrs.get("usagetype"), "description": dim.get("description"),
                                 "unit": dim.get("unit"), "usd": float(dim["pricePerUnit"].get("USD", 0))})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    q = sub.add_parser("lookup", help="print Price List rows for a model name (read-only)")
    q.add_argument("--model-name", required=True)
    q.add_argument("--region", default=app_config().model.region)
    w = sub.add_parser("set", help="record a price after checking it against the lookup output")
    w.add_argument("--model-id", required=True)
    w.add_argument("--input-per-1k", type=float, required=True)
    w.add_argument("--output-per-1k", type=float, required=True)
    w.add_argument("--source", required=True)
    a = ap.parse_args(argv)
    path = resolve(app_config().model.pricing_file)
    if a.cmd == "show":
        print(path.read_text())
    elif a.cmd == "lookup":
        for r in _price_list_lookup(a.model_name, a.region):
            print(f"{r['usd']:.8f} USD / {r['unit']:<12} {r['usagetype']}  | {r['description']}")
    else:
        table = _table() or {"currency": "USD"}
        table.setdefault("models", {})[a.model_id] = {"input_per_1k": a.input_per_1k, "output_per_1k": a.output_per_1k,
                                                       "source": a.source, "retrieved": date.today().isoformat()}
        path.write_text(yaml.safe_dump(table, sort_keys=False))
        print(f"recorded price for {a.model_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
