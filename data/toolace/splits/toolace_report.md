# ToolACE HighValue Dataset Diagnostics

## Core Counts
| Metric | Value |
|---|---|
| Total trajectories | 11146 |
| Passing trajectories | 0 |
| Quarantined trajectories | 0 |
| Train / Val / Test | 11146 / 0 / 0 |
| Unique fingerprint families | 8979 |
| Unique tool families | 6 |
| Unique subset_types | 1 |

## Structural Metrics
| Metric | Value |
|---|---|
| Mean / Median depth | 0.000 / 0.000 |
| Mean / Median RID | 0.000 / 0.000 |
| Mean / Median ESD | 0.000 / 0.000 |
| Mean / Median TUS | 0.000 / 0.000 |
| TUS p90 / p95 / p99 | 0.000 / 0.000 / 0.000 |

### Curriculum Tier Distribution
- `unknown` 11146 |############################

### Subset Type Distribution
- `unknown` 11146 |############################

## Behavioral Flags
| Metric | Value |
|---|---|
| has chained call | 0.00% |
| has state reuse | 0.00% |
| has error recovery | 0.00% |
| has clarification | 0.00% |
| has parallel calls | 0.00% |
| has delayed constraint | 0.00% |
| has long context | 0.00% |

## Split Quality (Train vs Eval)
| Metric | Value |
|---|---|
| TUS distribution divergence (JSD) | 0.5000 |
| Curriculum tier divergence (JSD) | 0.5000 |
| Subset type divergence (JSD) | 0.5000 |
| Tool family divergence (JSD) | 0.5000 |
| Fingerprint family leakage count | 0 |
| Schema overlap count | 0 |

## Long Context Audit
| Metric | Value |
|---|---|
| Trajectories >2048 tokens | 0 |
| Trajectories >4096 tokens | 0 |
| Mean RID (long subset) | 0.000 |
| Mean ESD (long subset) | 0.000 |
| Truncation risk estimate | 0.200 |

Warnings:
- mean_long_context_esd < 0.4: long-context continuation supervision is weak

## Curriculum Readiness Audit
| Metric | Value |
|---|---|
| Enough Tier 1 warmup | False |
| Enough Tier 2 chaining | False |
| Enough Tier 3/4 advanced | False |
| TUS monotonic across tiers | True |

Tier counts:
- `unknown` 11146 |############################

Warnings:
- Tier 1 warmup is underpowered
- Tier 2 chaining phase is underpowered
- Tier 3/4 advanced phase is underpowered

## Representative Examples
- Highest TUS examples: see `representative_samples.highest_tus_examples` in JSON report
- Lowest TUS examples: see `representative_samples.lowest_tus_examples` in JSON report
- Best chained_dependency examples: see JSON report
- Best clarification_flow examples: see JSON report
- Highest context-pressure examples: see JSON report
