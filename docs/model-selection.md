# Model access and cost control

SiliconOps calls one tool-capable model through the Bedrock Converse API. The model id, region and
AWS profile are environment settings (`.env`), never code.

## Setting up an account

1. Use a dedicated AWS profile with least privilege: `bedrock:InvokeModel` on the chosen model (and its
   inference profile), plus `bedrock:List*`/`Get*` for discovery and `pricing:GetProducts` to verify prices.
2. Check which models the account may invoke and whether promotional credits apply to them
   (Billing → Credits → applicable products). AWS first-party models are billed as Bedrock usage;
   some third-party models are billed through AWS Marketplace, which promotional credits may not cover.
3. Pick a model that supports tool use in Converse (`toolChoice: any`), then record its price:

```bash
.venv/bin/python -m siliconops.llm.pricing lookup --model-name "<model name>" --region <region>   # read-only
.venv/bin/python -m siliconops.llm.pricing set --model-id <id> --input-per-1k <usd> --output-per-1k <usd> \
    --source "AWS Price List API, <region>, <date>"
```

4. Put the choice in `.env`:

```
AWS_PROFILE=siliconops
SILICONOPS_MODEL_ID=<model or inference profile id>
SILICONOPS_BEDROCK_REGION=<region>
```

## How spend is bounded

| Layer | Limit | Behaviour |
|---|---|---|
| Global | `budgets.global_usd_cap` = $18.00 | checked under a row lock before every call, against settled spend + open reservations |
| Investigation | `max_model_cost_usd` (default $0.60) and `max_model_calls` (24) | exceeded → the investigation ends `inconclusive` with reason `budget_exhausted` |
| Call | `maxTokens` = 1200, always set | the reservation assumes the full output, so a call cannot exceed what was reserved |
| Unknown billing | timeout after sending | reservation kept as spent (conservative) |
| Unpriced model | — | refused before any call |

The ledger is an estimate from the price table; AWS billing is authoritative. Add an AWS Budget alert
(for example at $10 and $16) as an independent backstop.

## Models tried

Tried on Amazon Bedrock (us-east-1) in December 2026 on the inferlab incidents. The replay rows resend
one recorded patch-writing turn (3 samples each) using the full tool schema in place at the time.

| Model | How tested | Result |
|---|---|---|
| Mistral Large 3 (675B) | full investigations | **chosen.** With the simplified tool schema it resolved all three incidents ($0.02–$0.10 each) |
| Amazon Nova Pro | 2 full investigations | reproduced the regression; every unified diff it wrote failed to apply |
| Devstral 2 (123B) | 2 full investigations | returned empty turns at the output-token limit |
| Qwen3 Coder Next | replay | quotes sent as HTML entities or curly quotes, newlines dropped |
| GLM 4.7 | replay | quotes sent as HTML entities |
| DeepSeek V3.2 | replay | truncated code in 2 of 3 samples |
| Kimi K2.5 | replay | truncated or wrong replacement text |
| GPT-OSS 120B | replay | ignored the forced tool choice and called `read_source` instead |

Anthropic Claude models were not available on the account without a separate use-case form.
The models in the replay rows were not retested with the simplified schema; doing that properly
belongs in the evaluation corpus.
