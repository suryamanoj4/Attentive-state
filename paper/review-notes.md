# Internal review notes

These notes are not part of the paper. They preserve the claim–evidence map, the five-dimension self-review, and the production checklist for the authors.

## Claim–evidence map

| Claim | Evidence | Status |
|---|---|---|
| Attention strictly enlarges the readout class at fixed state | Proposition 1, hard-attention proof; slot-selectivity experiments | Supported for the hard/zero-temperature case; finite-temperature version is future work |
| The readout cannot increase the state-tracking class | Proposition 2, TC⁰ composition corollary | Supported as a corollary under the stated assumptions |
| Diagonal A5 is insensitive to the readout | 1.7% with attention and linear at 1280/2560/5120 | Supported |
| Block-dense A5 benefits from attention | 87.9% vs 40.0% at 5120 | Supported |
| Cascade block-init is a block-diagonal prior, not learned leakage | Leakage logit ≈ −7.8, sigmoid ≈ 0.0004; gate stays closed | Supported; seed-fragile |
| Exact block-diagonal closure is not better | Hard floor −30: 42.3% vs 66.7% at −10 | Supported negative result |
| Attention readout is cheap at 16 queries | +16.5 p8 at 24,708; +1.9% params at 66,624; wall ~same | Supported |
| The attention advantage is interference-dependent | 16/16 bridge +16.5; 16/0 query bridge −4.7 at 16 queries; gated unchanged 15.1 vs 15.3 | Supported; token-budget caveat |
| Rank alone does not close the gap | rank-64 12.2% vs attention 37.6% at p8 | Supported |
| Native L=4, d=32 is a sweet spot | 88.0% vs 34.9/55.7/10.7/37.4 other geometries | Supported; geometry confound noted |
| Hybrid bias +2 recovers most attention gain | 34.0 vs 26.0 at p8; gate analysis | Supported |
| Low-rank SRR matches full attention cheaply | A5 r8 26.0 vs attention 67.5; MQAR r4 19.1 vs 30.6; gate open | Not supported; negative probe |
| Readout is \(O(TL)\), not \(O(T^2)\) | Architecture; no sequence attention | Supported by construction |

## Five-dimension self-review

**Contribution.** Clean conceptual separation, a corollary limit, and a controlled dissociation with a cascade block-diagonal prior and an interference boundary. Mechanism paper, not a SOTA method. **Pass for TMLR.**

**Writing clarity.** Terminology is stable; tables and figures are self-contained. The H2 and cascade corrections are explicit. **Needs production revision:** trim length, convert to TMLR LaTeX, and proofread.

**Experimental strength.** 270 runs, 3 seeds, paired controls, parameter budgets, per-seed tables. Main effects large and consistent. **Known limitations:** fixed LR, no real LM, seed variance in slots/cascade; matched-token 16/0 control is future work.

**Evaluation completeness.** Readout families, state types, rank, slots, cascade init, hybrid, efficiency, query bridge, cascade controls, hard-init/hard-floor controls, and negative method probes are covered. The proof scope is stated explicitly in the paper.

**Method design soundness.** The diagnostic is practical; no method is claimed. The SRR and low-rank-leakage probes are negative and reported only in passing. **Pass for the mechanism claims.**

## Production checklist

1. Convert `draft.md` to the TMLR LaTeX style; move full tables to the appendix.
2. Add the code/archive DOI or supplementary repository link.
3. Proofread the camera-ready for terminology consistency and table numbering.
