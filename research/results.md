# Results: The Readout Is Not the Recurrence

Combined results from the full 60-run study (`102783`), the 93-run follow-up
matrix (`103960` + `105433`), 51 controls (`106160`), the 12-run query bridge
(`107089` + `107286`), the 39-run SRR pilot (`107340`), 6 cascade-LR runs (`107996`), 6 hard-init controls (`108248`), and 3 hard-floor runs (`108511`). All 270 runs
completed.

## Data and provenance

| Item | Value |
|---|---|
| Full study | 60 runs, 4×1080 Ti, job `102783` |
| Follow-up matrix | 93 runs, jobs `103960` (timed out at 60) and `105433` (completed the remaining 33) |
| Controls | 51 runs, job `106160` |
| Query bridge | 12 runs, jobs `107089` (9) and `107286` (3 reruns) |
| SRR pilot | 39 runs, job `107340` |
| Cascade LR robustness | 6 runs, job `107996` |
| Hard-init controls | 6 runs, job `108248` |
| Hard-floor closure | 3 runs, job `108511` |
| Total completed | **270 runs**, 3 seeds per cell where applicable |
| Combined tidy data | `runs/combined_results/all_runs.csv` (2,019 metric rows) |
| Aggregated data | `runs/combined_results/summary.csv` |
| Generated tables | `runs/combined_results/key_tables.md` |
| Follow-up archive | `runs/server_followups_105433/readout_followups_105433.tgz` |
| Control archive | `runs/server_controls_106160/readout_controls_106160.tgz` |
| Query-bridge trees | `runs/server_qbridge/qbridge_107089/`, `runs/server_qbridge/qbridge_rerun_107286/` |
| SRR pilot tree | `runs/server_srr_107340/srr_pilot_107340/` |
| Cascade LR tree | `runs/server_cascade_lr_107996/cascade_lr_107996/` |
| Hard-init tree | `runs/server_cascade_hardinit_108248/cascade_hardinit_108248/` |
| Hard-floor tree | `runs/server_cascade_hardfloor_108511/cascade_hardfloor_108511/` |
| Follow-up run tree | `runs/server_followups_105433/followups_103960/` |
| Full-run tree | `runs/server_102783/full_102783/` |
| Reproduction script | `scripts/combine_results.py` |

All percentages below are mean accuracy over three seeds unless noted. `n=3`
means three seeds.

## 1. A5 state tracking: the transition and its initialization are the lever

Full-run A5, trained on lengths 3–20 and evaluated at long lengths:

| State | Readout | Params | Wall (min) | len1280 | len2560 | len5120 |
|---|---|---:|---:|---:|---:|---:|
| block-diagonal | attention | 100,480 | 32 | 100.0 | 100.0 | **87.9** |
| block-diagonal | linear | 100,412 | 29 | 71.5 | 53.1 | 40.0 |
| cascade | attention | 134,528 | 32 | 39.0 | 32.0 | 19.1 |
| cascade | linear | 134,460 | 30 | 47.1 | 40.9 | 35.4 |
| diagonal | attention | 66,432 | 12 | 1.7 | 1.7 | 1.7 |
| diagonal | linear | 66,364 | 9 | 1.7 | 1.7 | 1.7 |

Two things are unambiguous:

- **Diagonal fails at 1.7% regardless of the readout.** Attention cannot make a
  diagonal recurrence represent A5 composition. This is the clean negative
  result: the readout is not the recurrence.
- **Block-dense works, and the readout is the bottleneck there.** Attention
  lifts 40.0% → 87.9% at length 5120 for +8.8% wall time and +68 parameters
  (0.07% of the model). Once the state has the right transition, the readout
  class determines whether that capacity can be used.

The cascade is the interesting middle case: with random initialization,
attention is *worse* than linear (19.1% vs 35.4%). The follow-up explains why.

### Cascade initialization is a block-diagonal prior, not learned leakage

| Experiment | Init | Readout | Params | len1280 | len2560 | len5120 |
|---|---|---|---:|---:|---:|---:|
| full | random | attention | 134,528 | 39.0 | 32.0 | 19.1 |
| follow-up | random | attention | 134,528 | 38.9 | 31.8 | 19.1 |
| follow-up | block-diagonal | attention | 134,529 | 68.2 | 67.7 | **66.7** |
| full | random | linear | 134,460 | 47.1 | 40.9 | 35.4 |

Per-seed at length 5120:

| Init | seed 0 | seed 1 | seed 2 | Mean |
|---|---:|---:|---:|---:|
| random | 50.5 | 2.4 | 4.5 | 19.1 |
| block-diagonal | 100.0 | 2.4 | 97.6 | 66.7 |

Block-diagonal initialization raises the mean from 19.1% to 66.7% and beats the
cascade linear baseline (35.4%). Two of three seeds solve the task; one still
collapses.

**Checkpoint analysis changes the mechanism.** In the block-init runs the learned
leakage logit ends at \(-7.8\) to \(-7.9\), i.e. sigmoid \(\approx 0.0004\). The
gate stays closed. The model is effectively **block-diagonal**; the cascade
cross-slot path is not used. The intervention is a block-diagonal prior, not
learned leakage.

Learning-rate controls do not fix the failing seed:

| LR | Mean len5120 | Per-seed |
|---:|---:|---|
| 0.0005 | 66.4 | 98.8 / 2.5 / 97.8 |
| 0.001 | 66.7 | 100.0 / 2.4 / 97.6 |
| 0.002 | 18.4 | 43.1 / 2.4 / 9.8 |

Seed 1 fails at every LR, so the failure is not a learning-rate issue.

A follow-up with leakage init \(-20/-30\) (job `108248`) gave identical results,
mean 35.1% (99.8 / 2.4 / 3.0), but it was **not an exact-closure test**: the
softmax path still floored closed cross-slot logits at \(-10\), so only the gate
gradient changed. A true hard floor was then implemented as
`cascade_leakage_floor`.

The true \(-30\) floor (job `108511`) gave mean 42.3% at 5120
(57.6 / 2.4 / 66.8). Exact block-diagonal closure is **worse** than the \(-10\)
floor (66.7% mean): seed 0 drops from 100% to 57.6%, seed 2 from 97.6% to 66.8%,
and seed 1 remains at 2.4%. The tiny cross-slot leakage at \(-10\) is beneficial,
not the cause of the failure. The block-diagonal prior remains seed-fragile, and
the low-rank CLI path is not supported by the evidence.

## 2. MQAR: an interference- and capacity-sensitive attention advantage

### H1 full run: high readout budget, 16 queries

| State | Readout | Budget | Params | Train | p8 | p16 | p32 | p64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| block-diagonal | attention | 66,624 | 225,156 | 25.6 | **37.6** | **26.1** | **12.1** | **5.1** |
| block-diagonal | gated linear | 66,624 | 221,056 | 14.4 | 23.6 | 14.0 | 4.6 | 1.8 |
| diagonal | attention | 66,624 | 191,108 | 5.7 | 12.4 | 5.7 | 2.7 | 1.5 |
| diagonal | gated linear | 66,624 | 187,008 | 6.2 | 12.5 | 6.2 | 2.9 | 1.6 |

Paired attention − gated gaps:

| State | p8 | p16 | p32 | p64 | train |
|---|---:|---:|---:|---:|---:|
| block-diagonal | **+13.9** | +12.1 | +7.5 | +3.3 | +11.2 |
| diagonal | −0.0 | −0.5 | −0.3 | −0.2 | −0.5 |

At this budget, block-dense attention beats gated linear by 13.9 points at 8
pairs, with only +4,100 attention-specific parameters (+1.9% of total model
parameters). The diagonal gap is zero: again, no readout rescues the state.

### H2 follow-up: smaller budget, 8 queries — no replication

| Train condition | Readout | Budget | Params | Train | p8 | p16 | p32 | p64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8 pairs / 0 dist | attention | 24,708 | 192,388 | 11.4 | — | 4.4 | 2.3 | 1.4 |
| 8 pairs / 0 dist | gated | 24,708 | 192,384 | **32.2** | — | **12.0** | 3.4 | 1.7 |
| 8 pairs / 64 dist | attention | 24,708 | 192,388 | 10.6 | 10.5 | 3.5 | 2.2 | 1.4 |
| 8 pairs / 64 dist | gated | 24,708 | 192,384 | **26.6** | **26.8** | **8.6** | 2.3 | 1.5 |
| 32 pairs / 64 dist | attention | 24,708 | 192,388 | 4.7 | 10.0 | 7.2 | 4.6 | 2.9 |
| 32 pairs / 64 dist | gated | 24,708 | 192,384 | 4.9 | 8.6 | 7.1 | 4.8 | 3.4 |
| 64 pairs / 64 dist | attention | 24,708 | 192,388 | 1.8 | 1.3 | 1.9 | 1.8 | 1.6 |
| 64 pairs / 64 dist | gated | 24,708 | 192,384 | 1.9 | 1.3 | 1.9 | 1.7 | 1.6 |

Paired attention − gated gaps across the H2 block-dense grid:

| p8 | p16 | p32 | p64 | train |
|---:|---:|---:|---:|---:|
| **−3.5** | **−2.2** | −0.2 | −0.2 | **−6.1** |

At 64 pairs both methods are at chance (~1.56%). The H2 grid does **not**
replicate the H1 attention advantage. Attention underfits at low compression
(train 11.4% vs 32.2% at 8/0), and gated linear is better at 8 pairs.

**The H2 capacity bridge (job 106160) changed the interpretation.** The bridge
uses the H1 task (16/16, 16 queries) and sweeps the readout budget explicitly:

| Budget | Gated p8 | Attention p8 | Gap pp | Attention entropy p8 |
|---:|---:|---:|---:|---:|
| 24,708 | 15.1 | **31.6** | **+16.5** | 0.15 |
| 32,768 | 18.2 | 21.0 | +2.8 | 1.20 |
| 66,624 | 23.5 | **37.4** | **+13.9** | 0.87 |

At the tight 24,708 budget, attention beats gated by **16.5 points** with no
adapter on attention. At 66,624 the bridge exactly replicates H1. The H2
follow-up used **8 queries per sequence**; the bridge uses **16**. The earlier
H2 follow-up was therefore a **query-count/sequence-length confound**, not a
clean parameter-budget result. The query bridge below resolves the query-count
part.

The 32,768 point is not a clean capacity level: attention entropy is ~1.2
(soft/uncommitted), versus ~0.15 at 24,708 and ~0.87 at 66,624. It is a
seed/adapter/optimization artifact, not evidence for a monotonic capacity curve.

**The query bridge (jobs 107089 + 107286) completed the query test.** At
16 pairs / **0 distractors**, with the same 24,708 budget:

| Queries | Readout | n | Train | p8 | p32 | p64 |
|---:|---|---:|---:|---:|---:|---:|
| 8 | gated | 3 | 6.5 | **12.2** | 2.0 | 1.6 |
| 8 | attention | 3 | 6.1 | 11.6 | 3.0 | 1.7 |
| 16 | gated | 3 | **8.8** | **15.3** | **3.8** | 1.8 |
| 16 | attention | 3 | 5.8 | 10.6 | 2.5 | 1.6 |

Attention does **not** win at 16/0, even with 16 queries. Gated is slightly better
at 8 queries and clearly better at 16 queries. The simple query-count/
supervision explanation is therefore not supported.

The contrast with the 16/16 bridge is the important result:

| Task (16 queries, 24,708) | Gated p8 | Attention p8 | Gap |
|---|---:|---:|---:|
| 16 pairs / 16 distractors | 15.1 | **31.6** | **+16.5** |
| 16 pairs / 0 distractors | 15.3 | 10.6 | **−4.7** |

Gated performance is unchanged across the two conditions (15.1 vs 15.3);
attention changes dramatically (31.6 vs 10.6). The boundary is therefore
**interference/state content**, not query count alone. A caveat remains: the
16/0 sequences are shorter, so total tokens per step also differ; a matched-token
control would fully separate interference from sequence length.

The old confound table still explains why H2 and H1 are not directly comparable:

| | H1 block | H2 block |
|---|---:|---:|
| Queries per sequence | 16 | 8 |
| Readout budget | 66,624 | 24,708 |
| Attention readout params | 57,476 | 24,708 |
| Gated readout params | 53,376 | 24,704 |
| Adapter policy | both rank-128 | attention none, gated rank-16 |

The correct statement is: **attention readout is cheap and can beat gated linear
when the state must select among competing associations; it does not help when
the state is trivial, and it does not need a larger parameter budget at 16
queries.** The remaining boundary is interference/sequence content plus
commitment, not raw capacity.

### H2 full diagonal grid: the null result

The full-run H2 diagonal grid shows attention − gated gaps between −0.5 and +0.2
points across p8/p16/p32/p64 and all distractor conditions (n = 6–12 paired
cells). On a diagonal state, the attention readout has no advantage at any
compression level tested.

## 3. Rank sweep: rank alone is not the lever

Block-dense MQAR, train 16/16, 16 queries, `input_linear` readout:

| Rank | Params | Budget | p8 | p16 | p32 | p64 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 234,304 | 0 | 9.8 | 5.8 | 2.9 | 1.7 |
| 32 | 433,984 | 0 | **16.1** | **9.5** | **4.8** | **2.1** |
| 64 | 700,224 | 0 | 12.2 | 6.1 | 3.3 | 1.5 |

Rank-32 is best; rank-64 is not better. All are far below H1 attention (37.6%)
and gated (23.6%) at p8, even though rank-64 has ~3× the total parameters of the
H1 attention model. **Rank alone does not close the gap.** The result is
consistent with the readout *form* (state-dependent routing) mattering, not just
linear rank or parameter count. Caveat: `input_linear` was not parameter-matched
to the attention readout; its parameters live in the input projection.

## 4. Slot ablation: native L=4 geometry is special

A5 block-dense, total state width fixed at 128, so `slot_dim` changes with L:

| L | slot_dim | Readout | Params | Budget | len1280 | len2560 | len5120 | Entropy @5120 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 128 | attention | 211,453 | 36,733 | 68.6 | 67.6 | 56.2 | 0.000 |
| 1 | 128 | slot-gated | 211,262 | 36,733 | 47.1 | 26.8 | 14.4 | 0.000 |
| 1 | 128 | slot-max | 211,388 | 36,733 | 68.2 | 60.3 | 42.1 | — |
| 2 | 64 | attention | 137,342 | 28,542 | 32.6 | 17.5 | 9.5 | 0.000 |
| 2 | 64 | slot-gated | 137,340 | 28,542 | 60.2 | 46.2 | 31.4 | 0.013 |
| 2 | 64 | slot-max | 137,336 | 28,542 | 11.5 | 6.6 | 4.1 | — |
| 4 | 32 | attention | 100,480 | 24,448 | 100.0 | 100.0 | **88.0** | 0.004 |
| 4 | 32 | slot-gated | 100,344 | 24,448 | 99.4 | 91.6 | 66.9 | 0.471 |
| 4 | 32 | slot-max | 100,336 | 24,448 | 11.5 | 6.5 | 4.1 | — |
| 8 | 16 | attention | 82,436 | 22,404 | 62.2 | 48.5 | 41.5 | 0.032 |
| 8 | 16 | slot-gated | 82,288 | 22,404 | 7.6 | 4.6 | 3.2 | 0.439 |
| 8 | 16 | slot-max | 82,272 | 22,404 | 40.4 | 22.7 | 12.0 | — |

Per-seed at length 5120:

| L | Readout | seed 0 | seed 1 | seed 2 | Mean |
|---:|---|---:|---:|---:|---:|
| 1 | attention | 96.5 | 69.4 | 2.7 | 56.2 |
| 1 | slot-gated | 22.1 | 2.4 | 18.6 | 14.4 |
| 1 | slot-max | 81.9 | 2.3 | 42.1 | 42.1 |
| 2 | attention | 16.3 | 2.4 | 9.8 | 9.5 |
| 2 | slot-gated | 20.6 | 71.3 | 2.4 | 31.4 |
| 2 | slot-max | 2.4 | 7.6 | 2.3 | 4.1 |
| 4 | attention | 100.0 | 64.1 | 100.0 | **88.0** |
| 4 | slot-gated | 71.5 | 43.7 | 85.4 | 66.9 |
| 4 | slot-max | 2.4 | 2.4 | 7.6 | 4.1 |
| 8 | attention | 22.0 | 2.4 | 100.0 | 41.5 |
| 8 | slot-gated | 4.7 | 2.4 | 2.4 | 3.2 |
| 8 | slot-max | 6.5 | 4.3 | 25.2 | 12.0 |

At the native L=4 geometry, the ordering is clean: **attention 88.0 >
slot-gated 66.9 > slot-max 4.1**. Attention and slot-gated are well above chance
on every seed; slot-max is near chance. Soft, state-content attention beats an
input-only slot gate and a hard max. Hard slot selection never works for L>1.

But the effect is not monotonic in L. At L=2, slot-gated (31.4) beats attention
(9.5). At L=8, attention is wildly seed-dependent (22 / 2 / 100), and slot-gated
collapses. L is confounded with `slot_dim` and the block geometry at fixed state
width, so this is **not** evidence that “more slots help.” It is evidence that
the readout must match the state geometry; L=4 is the architecture's native
geometry and the only one where all three attention seeds work.

## 5. Hybrid gate: a practical middle ground

MQAR, train 16/16, 16 queries, output gate off, readout budget 45,316:

| Gate bias init | Params | p8 | p16 | p32 | p64 |
|---:|---:|---:|---:|---:|---:|
| 0 | 212,996 | 26.0 | 18.0 | 8.3 | 3.1 |
| +2 (favor attention) | 212,996 | **34.0** | **25.2** | **12.4** | **3.6** |

Reference: H1 block attention is 37.6 / 26.1 / 12.1 / 5.1; gated is
23.6 / 14.0 / 4.6 / 1.8. Bias +2 recovers most of the attention advantage at
p8–p32 without committing to a single readout class. It remains below attention
at p64 (3.6 vs 5.1). The hybrid is a reasonable robust default, but it pays for
both branches and its gate is not logged, so branch usage is not yet measured.

## 6. Efficiency snapshot

| Condition | Readout | Params | Wall (min) | Metric | Accuracy |
|---|---|---:|---:|---|---:|
| A5 block | attention | 100,480 | 32 | len5120 | 87.9 |
| A5 block | linear | 100,412 | 29 | len5120 | 40.0 |
| A5 cascade random | attention | 134,528 | 32 | len5120 | 19.1 |
| A5 cascade random | linear | 134,460 | 30 | len5120 | 35.4 |
| A5 diagonal | attention | 66,432 | 12 | len5120 | 1.7 |
| A5 diagonal | linear | 66,364 | 9 | len5120 | 1.7 |
| MQAR H1 block | attention | 225,156 | 82 | p8 | 37.6 |
| MQAR H1 block | gated | 221,056 | 81 | p8 | 23.6 |

Attention over state is \(O(TL)\), not \(O(T^2)\): there is no sequence-length
attention and no KV cache over time. At the H1 budget, attention over gated costs
**+1.9% total parameters** and **+13.9 points** at 8 pairs, with essentially the
same wall time. The readout itself is 18% of per-token compute in the block case
and 11% in the cascade case; the transition is the expensive object (block-dense
costs \(b\times\) the diagonal transition). In the diagonal case the readout is
53% of per-token compute because the constant-gate recurrence is nearly free —
and it buys zero accuracy. That is the worst-case regime for the intervention.

Caveat: wall-clock numbers are end-to-end, tiny-scale, and unoptimized; the
readout attention is not fused and materializes K/V at every token. Treat them as
scaling indicators, not deployment throughput.

## 7. The complete picture

### What the full matrix says

1. **State tracking is set by the transition and its initialization.**
   Diagonal A5 is 1.7% with every readout. Block-dense is 87.9% with attention and
   40.0% with linear. Cascade is 19.1% with random init and 66.7% with
   block-diagonal init (two of three seeds near 100%). The readout cannot create
   tracking capacity; it can only use the capacity the state already has.

2. **Attention readout is cheap but interference- and commitment-sensitive.**
   On the interfered 16/16 task, attention beats gated by 16.5 points at 24,708
   parameters and by 13.9 points at 66,624; the tight-budget model has no adapter
   on attention. On the 16/0 query bridge, gated wins at both 8 and 16 queries
   (12.2 vs 11.6; 15.3 vs 10.6). The boundary is not “attention needs extra
   parameters,” and it is not simply query count: attention pays when the state
   must select among competing associations. The 32k bridge point is
   soft/uncommitted (entropy ~1.2), not a clean capacity level.

3. **Rank is not the mechanism.**
   Rank-64 `input_linear` has ~3× the parameters of the H1 attention model and
   still reaches only 12.2% at p8 vs 37.6% for attention. Rank-32 is the best
   linear-rank condition (16.1%) but still far below attention. The state-
   dependent softmax routing, not raw rank, is doing the work.

4. **Slot geometry matters, and the gain is not “more slots.”**
   At L=4, attention (88.0) > slot-gated (66.9) > slot-max (4.1), all seeds above
   chance. At L=2, slot-gated beats attention; at L=8, attention is seed-fragile
   and slot-gated collapses. L is confounded with slot width and block geometry.
   The defensible claim is “attention beats cheaper selectors at the native
   geometry,” not “attention scales with slots.”

5. **Initialization can dominate the readout.**
   Cascade random init makes attention worse than linear (19.1 vs 35.4);
   block-diagonal init raises attention to 66.7. This is the strongest new
   mechanism result: a readout can be expressively sufficient and still fail
   because optimization never reaches the useful transition. One seed still
   fails, so the barrier is reduced, not eliminated.

6. **The hybrid is a useful compromise.**
   Gate bias +2 recovers most of the attention advantage (34.0 vs 26.0 at p8)
   without choosing one readout class. It is not a free replacement for
   attention, and it pays for both branches.

### Updated thesis

The original thesis survives, but it needs an interference/commitment clause:

> **The readout is not the recurrence.** Attention over state can enlarge the
> readout class and exploit a state that already contains the information, but it
> cannot increase the state-tracking class. The transition and its initialization
> are the lever for tracking. Whether attention readout helps is conditional on
> interference/state content, attention commitment/optimization, slot geometry,
> and — only secondarily — readout capacity.

The clean dissociation is:

- **Diagonal A5:** readout is irrelevant; state is the bottleneck.
- **Block-dense A5:** state is sufficient; readout is the bottleneck; attention
  is a cheap, large win.
- **Cascade A5:** state is expressive enough, but random initialization hides it;
  initialization is the bottleneck; attention can win after block-diagonal init.
- **MQAR H1:** interfered 16/16 task; attention wins.
- **MQAR H2:** 8 queries or no distractors; attention underfits and gated wins.
- **MQAR 16/16 bridge:** 16 queries with interference; attention wins.
- **MQAR 16/0 query bridge:** 8 and 16 queries; gated wins, so query count
  alone is not the driver. Interference/state content is.
- **Slot L=4:** geometry matches the native state; attention wins.
- **Slot L=2/L=8:** geometry/optimization mismatch; cheaper selectors or
  attention instability dominate.

### What this means for the paper

- **TMLR is still the right primary target.** The paper now has a stronger
  mechanism story: a clean diagonal negative, a block-dense positive, a cascade
  initialization result, a slot-geometry boundary, and an honest
  interference/commitment boundary on MQAR.
- **The cascade-init result is a block-diagonal prior.** It separates
  expressivity from optimization, but checkpoint analysis shows the learned
  leakage gate stays closed; the cascade cross-slot path is not used. The
  intervention is a block-diagonal prior, not learned leakage.
- **The L=4 slot result is the cleanest readout-class result.** Attention beats
  both an input-only slot gate and a hard max at the native geometry, all seeds.
- **The H2 result must be framed as an interference/commitment boundary, not a
  capacity or query-count refutation.** The 16/16 bridge shows attention wins at
  24,708 params; the 16/0 query bridge shows gated wins at both 8 and 16 queries.
  The paper’s MQAR claim is not “attention needs more parameters” or “more
  queries”; it is “attention pays under interference and needs a committed
  routing solution.” The token-budget caveat remains.
- **Two cheap-method probes were negative.** A low-rank slot-residual router and
  a low-rank/closed-leakage cascade did not beat the simpler alternatives. They
  are reported as negative controls, not as a method direction.
- **The main open question is optimization, not architecture.** The block-dense
  readout and the block-diagonal prior are seed-sensitive; seed 1 fails on A5
  under every leakage/LR condition tested. A robust optimization study is the
  natural next step if the work is extended.

### Open questions for future work

The controlled study is complete. The remaining questions are:

1. **Matched-token 16/0 control.** The 16/0 query bridge is shorter than 16/16;
   matching total tokens would separate interference from sequence length.
2. **Robust block-diagonal optimization.** Seed 1 fails on A5 under every
   leakage/LR condition tested. A focused optimization study (initialization,
   attention temperature/commitment, seed averaging) is the natural extension.
3. **Formal proof review.** Proposition 1 is hard/zero-temperature; Proposition 2
   is a corollary. Tighten or explicitly scope the claims.
4. **Real-data check.** A 10M–50M matrix-state language-model study would test
   whether the dissociation survives outside the synthetic probes.

## 9. Control update (job 106160, 51 runs)

### H2 bridge

The bridge is summarized in section 2. The tight 24,708 budget is sufficient on
the interfered 16/16 task. The 16/0 query bridge later showed that query count
alone is not the driver: gated wins there even with 16 queries. The boundary is
interference/state content, with a sequence-length/token-budget caveat.

### Slot geometry

| L | slot_dim | Attention len5120 | Slot-gated len5120 | Seeds (attention) |
|---:|---:|---:|---:|---|
| 4 | 16 | 34.9 | 4.4 | 2.4 / 100.0 / 2.4 |
| 4 | 32 (prior) | **88.0** | 66.9 | 100.0 / 64.1 / 100.0 |
| 4 | 64 | 55.7 | 46.0 | 45.0 / 77.8 / 44.3 |
| 2 | 32 | 10.7 | **49.3** | 19.1 / 2.4 / 10.6 |
| 8 | 32 | 37.4 | 34.8 | 59.6 / 2.4 / 50.2 |

The native L=4, d=32 geometry remains the sweet spot. Narrower or wider slots
hurt; at L=2 the cheap slot gate wins; L=8 is seed-unstable. This is a geometry
effect, not a monotonic slot-count or width effect.

### Cascade leakage initialization

| Leakage logit | Mean len5120 | Per-seed |
|---:|---:|---|
| −10 | **66.7** | 100.0 / 2.4 / 97.6 |
| −6 | 53.7 | 100.0 / 2.4 / 58.8 |
| −4 | 33.0 | 85.4 / 2.4 / 11.2 |

Tighter closure is better; opening the leakage earlier hurts. Seed 1 is 2.4% at
all three values, so its failure is not caused by leakage magnitude. Checkpoint
analysis shows the learned leakage gate remains closed (sigmoid ≈ 0.0004); the
model is effectively block-diagonal. LR 5e-4 also leaves seed 1 at 2.5%, and
LR 2e-3 lowers the mean to 18.4%. The true hard-floor test (job `108511`) gives
mean 42.3% (57.6 / 2.4 / 66.8): exact closure hurts seeds 0 and 2 and does not
fix seed 1. The low-rank leakage path is not supported by the evidence.

### Hybrid learned gate (offline checkpoint analysis)

| Bias init | Seed | Gate mean | Fraction open | Attention entropy | p8 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.537 | 0.562 | 0.004 | 27.3 |
| 0 | 1 | 0.353 | 0.318 | 0.018 | 27.0 |
| 0 | 2 | 0.621 | 0.655 | 0.013 | 23.6 |
| +2 | 0 | 0.664 | 0.718 | 0.057 | 34.3 |
| +2 | 1 | 0.653 | 0.718 | 0.005 | 29.6 |
| +2 | 2 | 0.821 | 0.852 | 0.014 | 38.0 |

The learned hybrid gate does not collapse; bias +2 shifts gate usage toward the
attention branch and improves p8. The attention branch is near one-hot in the
hybrid (entropy 0.004–0.057), consistent with a committed routing solution. This
supports an SRR design with a residual gate and commitment/annealing rather than
a soft mixture.

## 10. SRR pilot: a negative result

The cheap-method prototype (`slot_residual`) was evaluated in job `107340`:
39 runs, 3 seeds, A5 block/diagonal and MQAR 16/16 + 16/0.

**Design.** A gated-linear branch plus a low-rank state-content slot router
(\(q=W_qx\), \(k_l=W_kh_l\), \(v_l=W_vh_l\)), with a scalar residual gate
\(y=y_{\text{lin}}+g(x)\odot y_{\text{res}}\). The residual output projection
and gate weight are zero-initialized; gate bias is \(-2.0\). Pilot configs:
`configs/srr/a5_srr.yaml`, `configs/srr/mqar_srr.yaml`. Readout parameters are
matched to the baselines (~24.3–24.9k on A5; ~24.5–24.9k on MQAR).

### A5 block-dense, len5120

| Readout | Accuracy | Params | Gate mean |
|---|---:|---:|---:|
| Gated linear | 21.1% | 24,444 | — |
| Attention | **67.5%** | 24,448 | — |
| SRR rank 4 | 9.5% | 24,445 | 0.993 |
| SRR rank 8 | 26.0% | 24,317 | 1.000 |
| SRR rank 16 | 4.1% | 24,573 | 0.999 |

### MQAR 16/16, p8

| Readout | p8 | Params | Gate mean |
|---|---:|---:|---:|
| Gated linear | 15.5% | 24,704 | — |
| Attention | **30.6%** | 24,708 | — |
| SRR rank 4 | 19.1% | 24,517 | 0.834 |
| SRR rank 8 | 16.9% | 24,645 | 0.687 |
| SRR rank 16 | 13.5% | 24,901 | 0.818 |

### Controls

- **A5 diagonal:** gated 1.7%, SRR8 1.7% at 5120.
- **MQAR 16/0:** SRR8 14.5% at p8 vs gated 15.3% and attention 10.6% from the
  query bridge.

### Interpretation

The gate opens, so the failure is not a closed-gate/commitment problem. The
low-rank router itself is insufficient: SRR8 is only +4.9 points over gated on
A5 and remains 41.5 points below attention; MQAR SRR4 is +3.6 over gated but
11.5 below attention. Increasing rank to 16 hurts. The current SRR is **not a
competitive cheap method**. This is a useful negative result: cheap state-content
routing is not automatically enough; the readout needs the full attention
capacity or a different routing mechanism. We do not pursue the low-rank router
or low-rank leakage further in this paper.

## 11. Caveats

- Three seeds per cell; several slot cells are seed-sensitive, so means alone are
  misleading. Per-seed tables are included.
- The slot ablation varies L and `slot_dim` together at fixed state width; it is
  not a pure slot-count manipulation.
- H2 differs from H1 in readout budget, adapter policy, and `n_queries`. The
  16/16 bridge shows attention wins at the tight 24,708 budget; the 32k point is
  soft/uncommitted. The 16/0 query bridge shows gated wins at both 8 and 16
  queries, so query count alone is not the explanation. The 16/0 sequences are
  shorter, so interference and token budget are not fully separated.
- Wall-clock numbers are end-to-end, tiny-scale, and unoptimized; they indicate
  scaling, not deployment throughput.
- No real language-model or 100M+ experiment. The claims are mechanism claims at
  tiny scale.
- The theory notes still need proof review; the empirical claims above do not
  depend on the unproven parts, but the paper's separation argument does.
