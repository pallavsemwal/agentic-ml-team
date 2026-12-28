# 0010 LLM providers

Status: accepted (Dec 24, 2026, requested by Pallav in #63)

- The provider is chosen per node, in the node's model setting: `anthropic:<model>` or `openai:<model>`. This extends "model per node" in [ADR 0008](0008-agent-node-design.md).
- Anthropic is the default. A name without a provider is a Claude model.
- Claude's prices are built in. The user adds the prices of the OpenAI models they use, in `MLTEAM_MODEL_PRICES`; the same setting can replace a built-in price.

## The contract every provider must meet

1. **Validated schema.** The provider is asked for JSON that fits the node's schema, and the reply is validated against that schema here too.
2. **Two retries, then fail.** An invalid, refused or cut-off reply is asked for again twice with the reason, then the run fails with it. One exception: the complete proposals in a cut-off reply of the proposer are kept if they pass the same checks (#119).
3. **Every reply's cost is recorded** before the reply is used, and counts towards the run and monthly caps ([ADR 0007](0007-acceptance-and-caps.md)). A reply without a token count stops the command.
4. **No price, no run.** A model without a known price is refused before the run starts. An OpenAI price must include cache writes, which OpenAI makes by itself and can charge above the input price. Where a cost is uncertain it is counted high: cached input is charged at the full input price.
5. **No data values.** A provider sees only the brief, target, metric, and column names and types, plus counts of rows and missing values.
6. **Keys stay in `.env`.** A missing or refused key is reported by the setting's name. A provider's own message about a refused key is dropped if it can repeat the key.

Retries, validation and cost are in one place (`llm.py`), shared by all providers. A provider (`providers.py`) only sends a prompt, reports why a reply ended early, and turns its errors into ours.

OpenAI calls use the Responses API with strict structured output, are not stored (`store: false`), and pin the standard service tier, so a project setting cannot choose a dearer one.

Why: Pallav wants to use either key, and to compare models node by node, without weakening the caps or validation.
Trade-off: each new OpenAI model needs its price typed in, and kept up to date, by hand. A call that times out or fails inside the provider may still be billed without us learning the cost; this is so for both providers.
