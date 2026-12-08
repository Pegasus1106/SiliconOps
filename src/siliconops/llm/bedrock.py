"""Amazon Bedrock provider using the Converse API.

Credentials come from the standard AWS chain; set AWS_PROFILE in .env to use a dedicated
profile. maxTokens is always set explicitly. botocore retries are limited to errors that are
not billed (throttling, 5xx before generation); the budget ledger treats a timeout after the
request was sent as possibly billed.
"""
from __future__ import annotations

import time

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError

from siliconops.llm.base import ModelTurn, ProviderError, Usage, parse_content

NOT_BILLED = {"ThrottlingException", "ValidationException", "AccessDeniedException", "ResourceNotFoundException",
              "ServiceQuotaExceededException", "ModelNotReadyException"}
RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "InternalServerException", "ModelTimeoutException"}


class BedrockProvider:
    name = "bedrock"

    def __init__(self, model_id: str, region: str):
        if not model_id:
            raise ValueError("no Bedrock model id configured (SILICONOPS_MODEL_ID)")
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region, config=Config(
            retries={"total_max_attempts": 3, "mode": "adaptive"}, connect_timeout=10, read_timeout=120))

    def converse(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int, temperature: float) -> ModelTurn:
        req = {"modelId": self.model_id, "system": [{"text": system}], "messages": messages,
               "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature}}
        if tools:
            req["toolConfig"] = {"tools": tools, "toolChoice": {"any": {}}}
        t0 = time.monotonic()
        try:
            resp = self.client.converse(**req)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "ClientError")
            raise ProviderError(f"{code}: {e}", billed_possible=code not in NOT_BILLED, retryable=code in RETRYABLE) from e
        except (ConnectTimeoutError, EndpointConnectionError) as e:
            raise ProviderError(f"connection failed: {e}", billed_possible=False, retryable=True) from e
        except ReadTimeoutError as e:
            raise ProviderError(f"read timeout: {e}", billed_possible=True, retryable=True) from e
        u = resp.get("usage", {})
        content = resp["output"]["message"]["content"]
        return ModelTurn(content=content, stop_reason=resp.get("stopReason", ""), latency_ms=int((time.monotonic() - t0) * 1000),
                         usage=Usage(u.get("inputTokens", 0), u.get("outputTokens", 0), u.get("cacheReadInputTokens", 0),
                                     u.get("cacheWriteInputTokens", 0)), tool_uses=parse_content(content))
