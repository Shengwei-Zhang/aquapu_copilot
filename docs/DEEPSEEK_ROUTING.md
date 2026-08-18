# DeepSeek Routing

AquaPU R&D Copilot uses one policy-backed routing entry point:
`backend.llm.routing.router.DeepSeekRouter`. The policy is versioned in
`config/deepseek_routing.yaml`; the current policy is `ds-routing-v1.4`.

v1.4 notes: large structured sample/formulation extraction uses Pro /
thinking=medium so final JSON retains output headroom. High thinking remains
for inheritance ambiguity, cross-pack reconciliation, and completeness audit.

## Route classes

- **Deterministic**: no provider call. Used for IDs, normalization, joins,
  table completeness, unit conversion, and schema checks.
- **Flash, non-thinking**: bounded classification and simple extraction.
- **Flash, thinking**: bounded tasks requiring limited reasoning.
- **Pro, high**: cross-table/cross-section reasoning and default procedure
  branch reconstruction.
- **Pro, max**: critical audit and explicit complexity escalation.

Routing considers task type, context size, cross-page/table requirements,
ambiguity, evidence conflicts, validation state, and risk. It does not route
every task to the most expensive model.

## Safety behavior

- Real API use requires `DEEPSEEK_ENABLE_REAL_API_TESTS=true` and an explicit
  real-run flag.
- CI and the default test suite do not call DeepSeek.
- Pro failures do not silently switch to Flash.
- Provider failures do not become mock successes.
- Cache keys include policy, model, task, prompt, and normalized context.
- Thinking and non-thinking requests use different validated payloads.
- Every configured model declares its context window. The executor checks the
  complete serialized request against context window minus reserved output and
  a safety margin; missing context-window configuration fails closed.

## Procedure branch policy

Procedure branch reconstruction starts at Pro high with compact output. It
escalates to Pro max only when the complexity threshold is reached, risk is
critical, evidence conflicts, validation fails, ambiguity remains, or max is
explicitly requested.

## Safe inspection

```bash
python -m backend.cli llm route validate
python scripts/show_deepseek_routes.py
python scripts/deepseek_routing_smoke_test.py --dry-run
```

These commands are dry-run operations unless real-provider execution is
explicitly enabled.

For implementation details and scenario tables, see
[DEEPSEEK_MODEL_ROUTING.md](DEEPSEEK_MODEL_ROUTING.md).
