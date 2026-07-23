# DeepSeek Routing Policy v1.3

- Policy version: `ds-routing-v1.3`
- Model context windows are configured explicitly; complete serialized requests
  are checked against reserved output and the configured safety margin.
- Procedure Branch default: `deepseek-v4-pro`, thinking enabled, `high`
- Compact output token ceiling: `8192` (66.7% below the former 24576 ceiling)
- No A/B test was rerun for this operational patch.

Procedure Branch escalates from Pro high to Pro max when its complexity score is
at least 5, risk is critical, shared-step inheritance complexity is high, a
Pro-high schema/Gold/evidence check fails, output remains ambiguous, or the
user explicitly requests max.

Complexity scoring: cross-page +2; at least three branches +2; conflicting
evidence +2; multiple candidate sample links +2; shared-step inheritance +1;
condition inheritance +1; ambiguous sample scope +1.

Every decision records route reason codes, complexity score, source route, and
escalation reason. Deterministic tasks remain local and do not invoke DeepSeek.
