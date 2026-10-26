# Sample sizes

Goal: record activation patterns for MoEfication and compare dense vs. MoE benchmark scores.

## Activations vs. scores

- **Activations need tokens and variety, not many samples.** Agent samples replay long conversations, so even a small run yields plenty of activation rows. Spread samples across domains and task types rather than adding more of the same.
- **Scores need many samples.** The standard error shrinks with the square root of the sample count, while dense-to-MoE conversion usually costs only a few points. Small runs only reveal large drops, so put samples into the benchmarks where differences should be measured.
- **Compare per sample.** Evaluate both models on the same samples and compare per-sample wins and losses, which is more sensitive than comparing averages. Sampling randomness adds noise between runs, so repeat runs if a difference is borderline.

## Global percentage

Samples per benchmark (± standard error in points at ~50% accuracy) and estimated runtime for one model. GDP.pdf, activation replay and Docker image pulls are excluded. Only the V100S speed is measured; the other GPUs are estimates.

| Percentage | GDPval | Terminal-Bench | SciCode | HLE | V100S | 10× P6000 | 1× H100 | 4× A100 |
|---|---|---|---|---|---|---|---|---|
| 5% | 11 (±15) | 5 (±22) | 4 (±25) | 34 (±9) | ~18 h | ~9 h | ~3 h | ~3 h |
| 10% | 22 (±11) | 9 (±17) | 7 (±19) | 67 (±6) | ~33 h | ~12 h | ~7 h | ~4 h |
| 20% | 44 (±8) | 18 (±12) | 13 (±14) | 134 (±4) | ~2.6 d | ~22 h | ~12 h | ~6 h |
| 30% | 66 (±6) | 27 (±10) | 20 (±11) | 201 (±4) | ~3.9 d | ~32 h | ~18 h | ~9 h |
| 50% | 110 (±5) | 45 (±7) | 33 (±9) | 334 (±3) | ~6.5 d | ~2.2 d | ~29 h | ~13 h |
| 75% | 165 (±4) | 67 (±6) | 49 (±7) | 501 (±2) | ~9.8 d | ~3.2 d | ~1.8 d | ~20 h |
| 100% | 220 (±3) | 89 (±5) | 65 (±6) | 668 (±2) | ~13 d | ~4.1 d | ~2.4 d | ~26 h |

## Recommendations

Every evaluation runs twice, once for the dense model and once for the MoE model, so the time spent is about double the runtimes above.

- **Separate activation and evaluation samples.** Record activations on samples past the evaluation limit, so the MoE model isn't built from the samples it is scored on.
- **Set percentages per benchmark.** HLE and SciCode give the most statistical power per hour. GDPval and Terminal-Bench are expensive and mainly add domain variety.

| Hardware | GDPval | Terminal-Bench | SciCode | HLE | Per model | Detects drops of about |
|---|---|---|---|---|---|---|
| V100S | 5% | 10% | 30% | 30% | ~39 h | 10 points on HLE, 20+ on the agent benchmarks |
| 10× P6000 | 10% | 20% | 50% | 30% | ~21 h | 10 points on HLE and SciCode, 20+ on the agent benchmarks |
| 1× H100 | 10% | 20% | 100% | 100% | ~19 h | 5 points on HLE, 10–15 on SciCode, 20+ on the agent benchmarks |
| 4× A100 | 20% | 30% | 100% | 100% | ~11 h | 5 points on HLE, 10–15 on SciCode, about 15–20 on the agent benchmarks |

A drop is detectable when it is about twice the paired standard error. Pairing the same samples across both models helps, so these thresholds are conservative.
