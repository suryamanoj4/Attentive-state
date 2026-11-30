# The Readout Is Not the Recurrence: What Attention Over State Can and Cannot Buy

**Draft v0.1 — TMLR submission draft.** All quantitative claims below come from the 267 completed runs at the time of writing (60 full study + 93 follow-up + 51 controls + 12 query bridge + 39 SRR pilot + 6 cascade LR + 6 hard-init controls). The SRR pilot is negative; the CLI pilot remains **[PENDING]**. This is a living draft: see Appendix D for the update checklist.

**Anonymous authors.** Paper under review. Code and configurations are available in the supplementary material.

---

## Abstract

Efficient sequence models increasingly augment a recurrent state with attention over that state. The intuition is that attending over state slots makes the model more expressive with fewer layers. This conflates two different capabilities: the **readout** class, which determines how the state is queried, and the **state-tracking** class, which determines what the recurrence can compute over time. We separate the two. Theoretically, we show that attention over a fixed state strictly enlarges the readout class, while a fixed-depth readout cannot enlarge the state-tracking class of the underlying recurrence; for diagonal state-space models the composed model remains in TC⁰ and cannot solve A5 for unbounded length. Empirically, we run a controlled 261-run study, crossing three transition families (diagonal, block-dense, and cascade) with linear, gated-linear, slot-gated, slot-max, and attention readouts on associative recall (MQAR) and group tracking (A5). The dissociation is clean: diagonal A5 stays at 1.7% with every readout, while a block-dense transition with an attention readout reaches 87.9% at length 5120 versus 40.0% for a linear readout. A cascade transition with random initialization is worse with attention than with linear (19.1% vs 35.4%), but a block-diagonal prior (whose learned leakage gate stays closed) raises attention to 66.7% (two of three seeds near 100%). On MQAR, the attention advantage is real but conditional: on the interfered 16/16 task it beats gated linear by 13.9 points at 8 pairs and by 16.5 points at the tight 24,708-parameter budget. Query count alone does not explain it: on a 16/0 control, gated wins at both 8 and 16 queries (12.2 vs 11.6 and 15.3 vs 10.6). Attention pays when the state must select among competing associations, not merely when it is queried more; the 32,768-parameter point is soft and uncommitted, not a clean capacity level. Rank alone does not close the gap (rank-64 input_linear: 12.2% at 8 pairs), and the native L=4, d=32 slot geometry is a genuine sweet spot (attention 88.0%, slot-gated 66.9%, slot-max 4.1%). Attention over state is cheap—\(O(TL)\), no sequence-length attention, no growing KV cache—but it is not a substitute for the transition. The transition and its initialization are the lever for tracking; the readout is an interference-, commitment-, and geometry-dependent multiplier.

---

## 1. Introduction

Efficient sequence models have converged on a small set of recurrent memory designs: diagonal or scalar state-space models, matrix-state linear attention, delta-rule memories, and block-structured transitions. A second line of work adds **attention over the state**: DART attends over Mamba-2 chunk states, Depth-Attention and Mixture-of-Depths Attention attend over transformer depth, and MS-SSM and BD-LRU mix multiple state scales or blocks. These methods are often motivated by a single intuition: if the model can attend over its state, it becomes more expressive with fewer layers.

That intuition conflates two claims. The first is about the **readout**: given a state \(H_t\), attention can choose which slot to read, with weights that depend on the state content. The second is about the **recurrence**: what the state can compute over time. A readout is a fixed-depth post-processing of the state; it can change how the state is queried, but it cannot create state-tracking capacity that the transition does not have. The distinction matters because the two claims have different design consequences. If attention over state buys tracking, it is a cheap substitute for block-dense transitions. If it only buys readout capacity, it is a cheap retrieval upgrade that must be paired with the right transition.

This paper tests the distinction directly. We define the standard readout family \(C(x)H\) and the depth-attention readout \(\mathrm{softmax}(q(x)K(H)^\top/\tau)V(H)\), and we compare them **at the same state, with the same transition, data, steps, and seeds**. We cross three transition families in the main experiments (diagonal, block-diagonal, cascade) with linear, input-linear, gated-linear, MLP, slot-gated, slot-max, attention, and hybrid readouts on two tasks: multi-query associative recall (MQAR) and cumulative group multiplication (A5). The broader transition ladder (cascade-full, full) is defined in Section 3 for context, but the empirical claims use the three families above. The full study, follow-ups, controls, query bridge, SRR pilot, and cascade LR robustness runs comprise 267 completed runs at the time of writing.

The experiments produce a dissociation rather than a uniform win. On A5, a diagonal recurrence is stuck at 1.7% at length 5120 with every readout, including attention. A block-dense transition with attention reaches 87.9%, versus 40.0% with linear. A cascade transition with random initialization is *worse* with attention (19.1% vs 35.4% linear), but initializing the cross-slot leakage closed raises attention to 66.7%, with two of three seeds near 100%. The state-tracking class is set by the transition and its optimization, not by the readout.

On MQAR, the attention readout is useful when the state already contains the information and the readout is the bottleneck. On the interfered 16/16 task, attention beats a strong gated-linear readout by 13.9 points at 8 pairs and by 16.5 points at the tight 24,708-parameter budget. Query count alone does not explain it: on a 16/0 control, gated wins at both 8 and 16 queries (12.2 vs 11.6 and 15.3 vs 10.6). The benefit is interference-dependent, not query-count-dependent. A 32,768-parameter bridge point is soft and uncommitted (attention entropy \(\approx 1.2\) nats), not a clean capacity level. Rank alone does not reproduce the gain: rank-64 input_linear has about three times the parameters of the attention model and reaches only 12.2% at 8 pairs. The native L=4, d=32 slot geometry is a genuine sweet spot; narrower or wider slots hurt, and at L=2 a cheap input-only slot gate wins. The attention readout is cheap—\(O(TL)\), no sequence-length attention, no growing KV cache—but it is not a free, universal upgrade.

**Contributions.**

1. **A conceptual separation.** We define readout expressivity and recurrence expressivity precisely and show why comparisons that vary parameters, interference, query supervision, and initialization at once cannot identify either.
2. **A separation result.** At a fixed state, depth attention strictly enlarges the readout class: a hard/zero-temperature attention readout can implement winner-take-all selection, which no input-only linear readout can implement for all states.
3. **A composition limit.** A fixed-depth readout cannot enlarge the state-tracking class of the recurrence; in particular, adding depth attention to a diagonal SSM leaves the model in TC⁰ and cannot solve A5 for unbounded length, assuming TC⁰ \(\neq\) NC¹.
4. **A controlled empirical dissociation.** Attention readout does not rescue diagonal A5, does rescue a block-dense A5 readout bottleneck, and can hurt a cascade until initialization is fixed. On MQAR, the attention advantage is interference- and commitment-dependent, not a simple parameter-capacity or query-count effect.
5. **A design principle and a diagnostic.** Compare linear and attention readouts at fixed state; if the gap is zero, spend compute on the transition or initialization, not the readout. If the gap is positive, the readout is the bottleneck, but check interference/state content, attention commitment, and slot geometry before adding capacity.

**Roadmap.** Section 2 positions the work. Section 3 fixes notation and defines the readout families. Section 4 states the theoretical separation and limit. Section 5 describes the controlled protocol. Section 6 reports the dissociation, the MQAR boundaries, the rank and slot ablations, and the efficiency measurements. Section 7 discusses the design principle and a preliminary cheap-method direction. Section 8 lists limitations; Section 9 concludes.

![Conceptual separation between readout and recurrence.](figures/fig1_concept.png)

*Figure 1. The conceptual separation. The transition and its initialization determine what the state can track; the readout determines how the state is queried. Attention over state changes the green readout block, not the red recurrence block.*

---

## 2. Related Work

**Efficient sequence models.** Modern recurrent sequence models differ mainly in their state geometry and transition. S4 and S4D use structured state-space transitions; Mamba adds input-dependent diagonal selection; Mamba-2 uses a scalar-times-identity transition with a matrix-valued state to enable the SSD chunked matmul. Gated linear attention, DeltaNet, and RWKV use matrix-valued states with diagonal decay, delta-rule writes, or low-rank corrections. These models are efficient because the transition is elementwise, diagonal, or low-rank, and because the recurrence admits a scan or chunked matmul. The field’s preference for diagonal or structured transitions is a deliberate efficiency choice, not evidence that the transition is irrelevant.

**Attention over state and depth.** DART treats Mamba-2 chunk states as a compressed KV cache and attends over them, improving associative recall without a full token-level KV cache. Depth-Attention and Mixture-of-Depths Attention attend over earlier layer outputs; Attention Residuals replaces the residual sum with a softmax over depth. MS-SSM mixes multiple resolution streams with an input-dependent linear scale mixer, and BD-LRU/BD-SLiCE use dense blocks inside a block-diagonal transition. These methods establish that state- or depth-level selection is useful. They do not isolate whether the gain comes from the readout class or from the state/transition that is being read.

**Expressivity and state tracking.** Merrill et al. show that diagonal SSMs are in TC⁰ and cannot solve A5 for unbounded length; Barrington’s theorem places A5 in NC¹. BD-SLiCE and PD-SSM show that block-dense transitions can solve A5 with one layer, and BD-LRU shows that moderate block sizes are practical. Our Proposition 2 is a corollary of these composition arguments: a fixed-depth readout is post-processing, so it cannot move the model out of the transition’s class. The contribution is the application to depth-attention readouts and the empirical dissociation, not a new circuit-complexity theorem.

**Readout controls.** The standard SSM readout is \(C_tH_t\), with \(C_t\) a function of the input. Gated linear readouts, slot gates, and mixtures of readouts are strong baselines. Our experiments include a gated-linear control, an input-only slot gate, a hard slot max, and a hybrid gate. The controls matter: a weak linear baseline would make attention look better than it is, and a readout whose input contains a projection of the state would make the “linear” baseline state-dependent through its input. We feed the readout only the token-encoder output, never the post-layer residual, and enforce this with a regression test.

**Positioning.** Our work is not a new architecture. It is a controlled test of what attention over state buys, with a theory that explains the limit and a set of boundaries that explain when the empirical gain appears. The closest architectural relatives are DART, Depth-Attention, MS-SSM, and BD-LRU; the closest theoretical relatives are the TC⁰/NC¹ arguments and the block-dense expressivity results.

---

## 3. Setup: Readout Versus Recurrence

### 3.1 State update

At each token \(t\), the model maintains a state \(H_t \in \mathbb{R}^{L \times d}\): \(L\) slots of width \(d\). The state is updated by an input-dependent affine recurrence

\[
H_t = g_t \odot (A_t H_{t-1}) + (1-g_t)\odot W_t u_t,
\]

where \(u_t\) is the token-encoder output, \(A_t\) is a transition, \(W_t\) is a write, and \(g_t\) is a gate. We study five transition families:

**Table 1.** Transition families. The main experiments use the first three; the bottom two are included for context and the broader architecture ladder.

| State type | Transition structure | Cost per token |
|---|---|---|
| Diagonal | elementwise decay, one scalar per slot | \(O(Ld)\) |
| Block-diagonal | dense \(b\times b\) blocks inside each slot | \(O(Ldb)\) |
| Cascade-chain | self plus previous slot, dense blocks | \(O(LdbS)\), \(S=2\) |
| Cascade-full | lower-triangular source mask, dense blocks | \(O(LdbS)\), \(S=L\) |
| Full | all-to-all slots, dense blocks | \(O(LdbL)\) |

The block size \(b\) is the compute–expressivity knob; the number of sources \(S\) controls cross-slot leakage. All transitions are row-normalized (softmax or signed-L1) so the forward state is bounded. A cascade transition with a scalar leakage gate can start from a block-diagonal transition and learn to open cross-slot mixing; this is the initialization control in Section 6.2.

### 3.2 Readout families

A readout maps \((H_t,u_t)\) to logits \(y_t\in\mathbb{R}^{o}\). The scientific contrast is between readouts whose mixing weights depend only on the input and readouts whose mixing weights depend on the state.

**Table 2.** Readout families. Only the last two have mixing weights that depend on the state.

| Readout | Form | State-dependent weights? |
|---|---|---|
| Linear | \(W\,\mathrm{vec}(H_t)\) | no |
| Input-linear | \(C(u_t)H_t\), low-rank or full | no |
| Gated linear | \(W_o(g(u_t)\odot W_s\mathrm{vec}(H_t))\) | no |
| MLP | two-layer MLP over \(\mathrm{vec}(H_t)\) | no (nonlinear, but state-only) |
| Slot-gated | per-slot logits, input-only softmax slot gate | no |
| Slot-max | per-slot logits, hard max over slots | no (hard selection) |
| Attention | \(\mathrm{softmax}(q(u_t)K(H_t)^\top/\tau)V(H_t)\) | **yes** |
| Hybrid | gate between attention and gated linear | **yes** (through attention) |

The attention readout is the only one whose mixing weights depend on the state. We compare at the same state and input; the question is which function of the state can be computed, not which sequence model is better. The readout’s input-side features are the token-encoder output only. The post-layer residual contains a projection of the recurrent state; using it would make even the “linear” readout state-dependent through its input and invalidate the separation. This was a real bug in the first harness and is now covered by a regression test.

### 3.3 Tasks

**MQAR.** The sequence contains key–value pairs, optional distractor pairs, and query keys; the target at each query is the corresponding value. Keys and values use separate vocabularies, so the model must bind key to value rather than memorize a joint token. The task tests associative recall and readout capacity. We train on short sequences and evaluate on a grid of pair counts and distractor counts.

**A5.** Each token is an element of the alternating group \(A_5\); the target at each position is the running product. A5 is the standard NC¹-complete state-tracking probe. A diagonal recurrence cannot represent the required permutations, while a block-dense transition of width at least 5 can. We train on lengths 3–20 and evaluate at lengths up to 5120.

**Metrics.** Accuracy is exact-match accuracy over supervised tokens. For efficiency we report parameter counts, per-token MACs, wall-clock time, and peak memory. Wall-clock numbers are end-to-end at tiny scale and are not optimized kernels; they indicate scaling, not deployment throughput.

### 3.4 What we mean by “readout class” and “state-tracking class”

The **readout class** is the set of functions \(\{H_t,u_t\}\mapsto y_t\) that a readout can compute at a fixed state. The **state-tracking class** is the set of sequence-level functions that the recurrence can compute over time. Attention over state changes the first; it does not change the second unless it changes the state update. The empirical dissociation is the test: a task that requires state tracking should be insensitive to the readout if the transition is the bottleneck, and a task that requires readout capacity should be sensitive to the readout if the state already contains the information.

---

## 4. Theory

We state three propositions. The first is the conceptual separation; the second is the limit; the third supports the cascade architecture. Full proof sketches are in Appendix A. We deliberately keep the theory narrow and label what is proved versus what is a corollary or a sketch.

### 4.1 Proposition 1: attention strictly enlarges the readout class

**Proposition 1 (separation).** Let \(L\ge 2\), \(d\ge 1\). There exists a function \(f:\mathbb{R}^{L\times d}\to\mathbb{R}^d\) and a depth-attention readout \(R_{\mathrm{att}}\) such that \(R_{\mathrm{att}}(H,u)=f(H)\) for all \(H,u\), but for every linear readout \(R_{\mathrm{lin}}(H,u)=C(u)H\) there exists an \(H\) with \(R_{\mathrm{lin}}(H,u)\neq f(H)\).

**Proof sketch (scalar \(L=2\)).** Let \(H=(h_1,h_2)\) and \(f(H)=\max(h_1,h_2)\). For a fixed \(u\), \(C(u)=(c_1,c_2)\) is fixed. On the open region \(h_1>h_2\), equality forces \(c_1=1,c_2=0\); on \(h_2>h_1\), it forces \(c_1=0,c_2=1\). Contradiction. On the attention side, take \(q=1\), \(K=V=I\), and \(\tau\to0\); the softmax converges to a one-hot weight on the larger slot, so the readout converges to the max. With hard attention the equality is exact.

**What this does and does not say.** The separation is at a fixed state and for the standard input-only linear readout family. It is not a statement about arbitrary nonlinear functions of the state, nor about sequence-level classes. It explains why attention can implement winner-take-all slot selection; it does not say that this selection is sufficient for a sequence task.

### 4.2 Proposition 2: the readout cannot increase the state-tracking class

**Proposition 2 (composition bound).** Let \(\mathcal{C}\) be a circuit class closed under composition with fixed-depth, poly-precision TC⁰ circuits. If the state sequence \((H_t)\) is computable in \(\mathcal{C}\) from \((x_t)\), and the readout is a fixed-depth TC⁰ circuit, then the output sequence \((y_t)\) is computable in \(\mathcal{C}\). In particular, if the state update is a diagonal SSM (TC⁰), adding a depth-attention readout keeps the model in TC⁰; assuming TC⁰ \(\neq\) NC¹, it cannot solve A5 for unbounded length.

**Proof sketch.** The diagonal state update is in TC⁰ (Merrill et al.). The readout is a fixed-depth circuit: matrix products, a softmax over \(L\) slots, and a value mix. With poly-precision and bounded logits, these are TC⁰-computable. Composition of TC⁰ functions is TC⁰. A5 is NC¹-complete (Barrington), so a TC⁰ model cannot solve it for unbounded length. The general statement is class-agnostic: the readout is post-processing, so it cannot enlarge the state update’s class.

**What this does and does not say.** This is a corollary of known circuit-complexity results, not a new theorem. It does not say that a diagonal model cannot solve A5 at a fixed length or with a larger finite width; it says the asymptotic class is unchanged. The empirical A5 result is the finite-width counterpart: at the widths and lengths we test, the diagonal model is stuck at 1.7%.

### 4.3 Proposition 3: cascade closure and stability

**Proposition 3a (closure).** Block upper-triangular transitions with the same block partition are closed under multiplication. **Proposition 3b (stability).** If \(\|A_t\|_\infty\le1\) and \(\|B_tu_t\|_\infty\le b\), then \(\|H_t\|_\infty\le\|H_0\|_\infty+tb\); if \(\|A_t\|_\infty\le1-\delta\), the state is exponentially forgetting. A sufficient condition is row-wise L1 normalization over the full block row, including leakage and input gates. **Proposition 3c (contains block-diagonal).** Setting the off-diagonal blocks to zero recovers a block-diagonal model.

The closure proof is one line; the stability proof is the standard infinity-norm argument. The contribution is the combination and its use in the architecture, not deep new mathematics. We do not claim that the cascade is strictly more expressive than block-diagonal at fixed block size, nor that it is maximally expressive.

### 4.4 What we do not prove

We do not prove a finite-temperature separation with an explicit margin; Proposition 1 is stated in the hard/zero-temperature limit, with a proof sketch. We do not prove a strict cascade separation or a finite-width routing theorem. We do not reprove TC⁰/NC¹; Proposition 2 is a corollary. These are honest scope boundaries, and they are reflected in the claims.

---

## 5. Experimental Protocol

### 5.1 Models and tasks

The main models use \(d_{\text{model}}=128\), 1–2 layers, \(L=4\) slots of width \(d=32\), block size \(b=4\) or \(8\), a causal token convolution (kernel 4 for MQAR, 1 for A5), and a learned initial state. MQAR models train for 20,000 steps with batch 64; A5 models train for 50,000 steps with batch 128. We use AdamW, learning rate \(10^{-3}\), cosine schedule, gradient clipping 1.0, and three seeds. The MQAR H1 readout budget is 66,624; the H2 follow-up uses 24,708; the H2 bridge sweeps 24,708 / 32,768 / 66,624 explicitly.

### 5.2 Readout controls

We compare linear, input-linear, gated-linear, MLP, slot-gated, slot-max, attention, and hybrid readouts. Parameter matching is done by a residual linear adapter on the smaller readout: the adapter is a rank-limited residual map on the flattened state, initialized to the identity (its up-projection is zero). The adapter makes total readout parameters close to a common budget, but it also adds compute; we report both matched and natural parameter counts. In the H2 follow-up the budget was the natural attention size, so attention received no adapter while gated received a rank-16 adapter. This asymmetry motivates the explicit budget bridge in Section 6.3.

### 5.3 What is controlled and what is not

**Controlled.** Data order and seeds are paired where possible; steps, batch size, and model width are fixed across readouts; the readout input never contains the post-layer residual; seeds are reported individually as well as averaged; the same evaluation grids are used across readouts.

**Not controlled.** We do not run a full learning-rate sweep for every architecture; the LR is fixed after pilot tuning. This is a limitation, because SSM recall is known to be LR-sensitive. The slot ablation varies \(L\) and slot width together at fixed total state width, so it is a geometry manipulation, not a pure slot-count manipulation. The MQAR H2 follow-up used 8 queries, while the H1 task used 16; the query bridge shows that query count alone is not the explanation, but the 16/0 control also differs in total sequence length, so interference and token budget are not fully separated.

### 5.4 Efficiency measurement

We report parameter counts, per-token MACs, wall-clock time, and peak memory. Wall-clock time is end-to-end training + evaluation on 4×1080 Ti, with a sequential PyTorch recurrence; it is not a kernel benchmark. The readout attention at every token materializes K/V and is not fused; a deployment implementation could compute the readout only at output positions and fuse the small slot attention.

---

## 6. Results

### 6.1 A5: the transition is the lever

![A5 at length 5120](figures/fig2_a5.png)

*Figure 2. A5 accuracy at length 5120. Attention readout does nothing for a diagonal state, is a large win for a block-dense state, and hurts a cascade until a block-diagonal prior is used.*

**Table 3.** A5 transition/readout dissociation at long lengths.

| State | Readout | Params | len1280 | len2560 | len5120 |
|---|---|---:|---:|---:|---:|
| Block-diagonal | Attention | 100,480 | 100.0 | 100.0 | **87.9** |
| Block-diagonal | Linear | 100,412 | 71.5 | 53.1 | 40.0 |
| Cascade, random init | Attention | 134,528 | 39.0 | 32.0 | 19.1 |
| Cascade, random init | Linear | 134,460 | 47.1 | 40.9 | 35.4 |
| Diagonal | Attention | 66,432 | 1.7 | 1.7 | 1.7 |
| Diagonal | Linear | 66,364 | 1.7 | 1.7 | 1.7 |

Two results are unambiguous. First, the diagonal state is stuck at 1.7% at every length with every readout. The attention readout cannot make a diagonal recurrence represent A5 composition. This is the clean negative result: the readout is not the recurrence. Second, the block-dense state works, and the readout is the bottleneck there: attention lifts 40.0% to 87.9% at length 5120 for +68 readout parameters (0.07% of the model). Once the state has the right transition, the readout class determines whether that capacity can be used.

The cascade is the middle case. With random initialization, attention is *worse* than linear (19.1% vs 35.4%). This is not because the readout class is insufficient; it is because the transition/optimization does not reach a useful solution.

### 6.2 Cascade initialization is a block-diagonal prior, not learned leakage

**Table 4.** Cascade initialization. The block-diagonal init keeps the learned leakage gate closed; the model is effectively block-diagonal, and the failing seed is not fixed by leakage magnitude or LR.

| Init | Readout | len1280 | len2560 | len5120 | Per-seed at 5120 |
|---|---|---:|---:|---:|---|
| Random | Attention | 39.0 | 32.0 | 19.1 | 50.5 / 2.4 / 4.5 |
| Block-diagonal | Attention | 68.2 | 67.7 | **66.7** | 100.0 / 2.4 / 97.6 |
| Random | Linear | 47.1 | 40.9 | 35.4 | 93.0 / 10.8 / 2.4 |

Block-diagonal initialization raises the mean from 19.1% to 66.7% and beats the cascade linear baseline (35.4%). Two of three seeds solve the task; one still collapses. The leakage-magnitude control shows that tighter closure is better: logit \(-10\) gives 66.7%, \(-6\) gives 53.7%, and \(-4\) gives 33.0%.

Checkpoint analysis changes the mechanism. In the block-init runs the learned leakage logit ends at \(-7.8\) to \(-7.9\), sigmoid \(\approx 0.0004\): the gate stays closed. The model is effectively **block-diagonal**; the cascade cross-slot path is not used. The intervention is a block-diagonal prior, not learned leakage. Learning-rate controls (5e-4: 66.4; 1e-3: 66.7; 2e-3: 18.4) do not fix seed 1; it fails at every LR. A \(-20/-30\) test (job 108248) gave identical means, 35.1% (99.8 / 2.4 / 3.0), but it was not an exact-closure test: in the softmax path the closed cross-slot logits were still floored at \(-10\), so only the gate gradient changed. A separate `cascade_leakage_floor` now enables a true floor; the \(-30\) run (job 108511) is in progress. The block-diagonal prior remains seed-fragile, and the low-rank CLI pilot is premature until that test lands. We return to this in Section 8.

### 6.3 MQAR: an interference- and commitment-dependent attention advantage

**H1: high budget, 16 queries.** On the block-dense state, attention beats gated linear at every evaluation pair count:

**Table 5.** MQAR H1: high budget, 16 queries. Attention beats gated on the block-dense state; the diagonal gap is zero.

| State | Readout | Budget | Params | Train | p8 | p16 | p32 | p64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Block-dense | Attention | 66,624 | 225,156 | 25.6 | **37.6** | **26.1** | **12.1** | **5.1** |
| Block-dense | Gated linear | 66,624 | 221,056 | 14.4 | 23.6 | 14.0 | 4.6 | 1.8 |
| Diagonal | Attention | 66,624 | 191,108 | 5.7 | 12.4 | 5.7 | 2.7 | 1.5 |
| Diagonal | Gated linear | 66,624 | 187,008 | 6.2 | 12.5 | 6.2 | 2.9 | 1.6 |

The paired attention − gated gap is **+13.9 / +12.1 / +7.5 / +3.3** points at p8/p16/p32/p64 on block-dense, and essentially zero on diagonal. At this budget attention costs +4,100 readout parameters (+1.9% of total model parameters) over gated and gains 13.9 points at 8 pairs. This is the clean cheap-readout result.

**H2 follow-up: 8 queries, 24,708 budget.** The H2 follow-up used 8 queries and varied training compression. Attention underfits at low compression: at 8 pairs/0 distractors, gated reaches 32.2% train and 12.0% at p16, while attention reaches 11.4% and 4.4%. At 8 pairs/64 distractors, gated reaches 26.8% at p8 and attention 10.5%. At 32 pairs/64 distractors the two are roughly tied (8.6 vs 10.0 at p8; 3.4 vs 2.9 at p64). At 64 pairs both are at chance (~1.56%). The paired gap across the H2 grid is **−3.5 at p8, −2.2 at p16, −0.2 at p32/p64, −6.1 train**.

**H2 bridge: 16 queries, explicit budgets.** The bridge changed the interpretation. At the H1 task (16/16), with 16 queries and an explicit budget:

**Table 6.** MQAR H2 bridge: 16 queries and explicit readout budgets. The tight 24,708 budget is sufficient on the interfered 16/16 task; the 32,768 point is soft/uncommitted.

| Budget | Gated p8 | Attention p8 | Gap | Attention entropy p8 |
|---:|---:|---:|---:|---:|
| 24,708 | 15.1 | **31.6** | **+16.5** | 0.15 |
| 32,768 | 18.2 | 21.0 | +2.8 | **1.20** |
| 66,624 | 23.5 | **37.4** | **+13.9** | 0.87 |

At the tight 24,708 budget attention wins by 16.5 points with no adapter; at 66,624 it replicates H1. The 32,768 point is soft and uncommitted (entropy ~1.2), not a clean capacity level.

**Query bridge: query count alone is not the explanation.** A 12-run bridge at 16 pairs / 0 distractors varied queries at the same 24,708 budget:

**Table 7.** MQAR query bridge at 16 pairs / 0 distractors. Attention does not reproduce the 16/16 advantage without interference.

| Queries | Readout | n | Train | p8 | p32 | p64 |
|---:|---|---:|---:|---:|---:|---:|
| 8 | gated | 3 | 6.5 | **12.2** | 2.0 | 1.6 |
| 8 | attention | 3 | 6.1 | 11.6 | 3.0 | 1.7 |
| 16 | gated | 3 | **8.8** | **15.3** | **3.8** | 1.8 |
| 16 | attention | 3 | 5.8 | 10.6 | 2.5 | 1.6 |

Attention is not better at 16/0 even with 16 queries; gated is slightly better at 8 and clearly better at 16. The contrast with the interfered 16/16 task is the key:

| 16 queries, 24,708 | Gated p8 | Attention p8 | Gap |
|---|---:|---:|---:|
| 16 pairs / 16 distractors | 15.1 | **31.6** | **+16.5** |
| 16 pairs / 0 distractors | 15.3 | 10.6 | **−4.7** |

Gated performance is unchanged (15.1 vs 15.3); attention changes dramatically (31.6 vs 10.6). The boundary is **interference/state content**, not query count alone. One caveat remains: the 16/0 sequences are shorter, so total tokens per step also differ; a matched-token control would fully separate interference from sequence length.

![MQAR readout gap](figures/fig3_mqar_gap.png)

*Figure 3. Attention − gated linear gap on MQAR. With 16 queries, attention is positive at both tight and generous budgets on the interfered 16/16 task; with 8 queries it is negative at low compression. The 8-query curve pools the H2 training conditions. The 16/0 query bridge is reported in Table 7; the 32.8k bridge point is soft/uncommitted, so it is not a third capacity level.*

**What this means.** The attention readout is not “free everywhere.” It pays when the state must select among competing associations, and it needs a committed routing solution. It does not need a large parameter budget at 16 queries: the 24,708 model wins on the interfered task. This corrects both the earlier capacity interpretation and the simpler query-supervision interpretation, and it motivates the SRR design in Section 7.3.

### 6.4 Rank alone does not close the gap

**Table 8.** Rank sweep on block-dense MQAR. Rank-64 does not close the gap to attention despite ~3× the parameters.

| Rank | Params | Budget | p8 | p16 | p32 | p64 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 234,304 | 0 | 9.8 | 5.8 | 2.9 | 1.7 |
| 32 | 433,984 | 0 | **16.1** | **9.5** | **4.8** | **2.1** |
| 64 | 700,224 | 0 | 12.2 | 6.1 | 3.3 | 1.5 |

Rank-32 is best; rank-64 is not better despite ~3× the total parameters of the H1 attention model. All are far below attention (37.6%) and gated (23.6%) at p8. The result is consistent with the readout *form* (state-dependent routing) mattering, not just linear rank or parameter count. Caveat: input_linear was not parameter-matched to attention; its parameters live in the input projection, and rank-32 has a high-variance seed (23.7% vs 12.5% and 12.2%).

### 6.5 Slot geometry: the native L=4, d=32 geometry is special

![Slot geometry](figures/fig4_slots.png)

*Figure 4. A5 accuracy at length 5120 for attention and input-only slot gating across slot geometries. The native L=4, d=32 geometry is the only one where attention is strong on every seed; narrower/wider slots hurt, L=2 favors the cheap gate, and L=8 is seed-unstable.*

**Table 9.** Slot geometry on A5 at length 5120. The native L=4, d=32 geometry is the only one where attention is strong on every seed.

| L | slot_dim | Attention | Slot-gated | Slot-max | Attention seeds at 5120 |
|---:|---:|---:|---:|---:|---|
| 1 | 128 | 56.2 | 14.4 | 42.1 | 96.5 / 69.4 / 2.7 |
| 2 | 64 | 9.5 | 31.4 | 4.1 | 16.3 / 2.4 / 9.8 |
| 4 | 32 | **88.0** | 66.9 | 4.1 | 100.0 / 64.1 / 100.0 |
| 8 | 16 | 41.5 | 3.2 | 12.0 | 22.0 / 2.4 / 100.0 |
| 4 | 16 | 34.9 | 4.4 | — | 2.4 / 100.0 / 2.4 |
| 4 | 64 | 55.7 | 46.0 | — | 45.0 / 77.8 / 44.3 |
| 2 | 32 | 10.7 | 49.3 | — | 19.1 / 2.4 / 10.6 |
| 8 | 32 | 37.4 | 34.8 | — | 59.6 / 2.4 / 50.2 |

At the native L=4, d=32 geometry, the ordering is clean: **attention 88.0 > slot-gated 66.9 > slot-max 4.1**, with attention and slot-gated well above chance on every seed and slot-max near chance. Soft, state-content attention beats an input-only slot gate and a hard max. Hard slot selection never works for L>1.

The effect is not monotonic. At L=2, slot-gated beats attention; at L=8, attention is seed-dependent and slot-gated collapses; at L=4, changing slot width to 16 or 64 hurts. L is confounded with slot width and block geometry at fixed state width, so this is not evidence that “more slots help.” It is evidence that the readout must match the state geometry.

### 6.6 Hybrid readout: a practical middle ground

**Table 10.** Hybrid gate. Favoring the attention branch at initialization recovers most of the attention advantage.

| Gate bias init | Params | Budget | p8 | p16 | p32 | p64 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 212,996 | 45,316 | 26.0 | 18.0 | 8.3 | 3.1 |
| +2 (favor attention) | 212,996 | 45,316 | **34.0** | **25.2** | **12.4** | **3.6** |

Reference H1 attention is 37.6 / 26.1 / 12.1 / 5.1; gated is 23.6 / 14.0 / 4.6 / 1.8. Bias +2 recovers most of the attention advantage at p8–p32 without choosing one readout class. Offline checkpoint analysis shows the learned gate does not collapse: bias 0 yields gate means 0.35–0.62 and fractions open 0.32–0.66; bias +2 yields gate means 0.65–0.82 and fractions open 0.72–0.85. The attention branch is near one-hot (entropy 0.004–0.057), consistent with a committed routing solution. The hybrid is a reasonable robust default, but it pays for both branches and its gate is not logged during training.

### 6.7 Efficiency

**Table 11.** Efficiency snapshot. Wall time is end-to-end, tiny-scale, and unoptimized; it indicates scaling, not deployment throughput.

| Condition | Readout | Params | Wall (min) | Metric | Accuracy |
|---|---|---:|---:|---|---:|
| A5 block | Attention | 100,480 | 32 | len5120 | 87.9 |
| A5 block | Linear | 100,412 | 29 | len5120 | 40.0 |
| A5 cascade random | Attention | 134,528 | 32 | len5120 | 19.1 |
| A5 cascade random | Linear | 134,460 | 30 | len5120 | 35.4 |
| A5 diagonal | Attention | 66,432 | 12 | len5120 | 1.7 |
| A5 diagonal | Linear | 66,364 | 9 | len5120 | 1.7 |
| MQAR H1 block | Attention | 225,156 | 82 | p8 | 37.6 |
| MQAR H1 block | Gated | 221,056 | 81 | p8 | 23.6 |

Attention over state is \(O(TL)\), not \(O(T^2)\): there is no sequence-length attention and no KV cache over time. At the H1 budget, attention over gated costs +1.9% total parameters and +13.9 points at 8 pairs, with essentially the same wall time. The readout itself is 18% of per-token compute in the block case and 11% in the cascade case; the transition is the expensive object (block-dense costs \(b\times\) the diagonal transition). In the diagonal case the readout is 53% of per-token compute because the constant-gate recurrence is nearly free — and it buys zero accuracy. That is the worst-case regime for the intervention.

Caveat: wall-clock numbers are end-to-end, tiny-scale, and unoptimized. The readout attention is not fused and materializes K/V at every token. Treat them as scaling indicators, not deployment throughput.

---

## 7. Discussion

### 7.1 The updated picture

The results support a simple but conditional thesis:

> **The readout is not the recurrence.** Attention over state can enlarge the readout class and exploit a state that already contains the information, but it cannot increase the state-tracking class. The transition and its initialization are the lever for tracking. Whether attention readout helps is conditional on interference/state content, attention commitment/optimization, slot geometry, and — only secondarily — readout capacity.

The clean dissociation is:

- **Diagonal A5:** readout is irrelevant; state is the bottleneck.
- **Block-dense A5:** state is sufficient; readout is the bottleneck; attention is a cheap, large win.
- **Cascade A5:** state is expressive enough, but random initialization hides it; initialization is the bottleneck; attention can win after block-diagonal init.
- **MQAR H1:** interfered 16/16 task; attention wins.
- **MQAR H2:** 8 queries or 16/0; attention underfits and gated wins.
- **MQAR 16/16 bridge:** 16 queries at 24,708 params; attention wins by 16.5, so capacity is not the main bottleneck.
- **MQAR 16/0 query bridge:** 8 and 16 queries; gated wins, so query count alone is not the driver.
- **Slot L=4:** geometry matches the native state; attention wins.
- **Slot L=2/L=8:** geometry/optimization mismatch; cheaper selectors or attention instability dominate.

### 7.2 A diagnostic for practitioners

The experiments suggest a cheap diagnostic before adding readout capacity:

1. Compare a strong gated-linear readout with a state-content attention readout at the same state and budget.
2. If the gap is ~0, the state is the bottleneck. Spend compute on the transition (block size, cascade leakage) or its initialization, not on the readout.
3. If the gap is positive, the readout is the bottleneck. Check interference/state content and attention entropy before adding parameters: an attention readout that stays soft (entropy \(\gg 0\)) is underfit, and a trivial state often lets gated linear match or beat attention.
4. If the gap is negative, the attention is hurting. Check initialization and slot geometry; a cheap slot gate or hybrid may be the better choice.

This diagnostic is not a substitute for a full architecture search, but it is a cheap two-run check that separates the two axes.

### 7.3 A cheap readout attempt: SRR is negative; CLI is unresolved

We tested the first cheap-method prototype, a **Slot-Residual Router (SRR)**: a
gated-linear readout plus a low-rank state-content residual,

\[
y_t = y^{\text{lin}}_t + g(u_t)\odot y^{\text{res}}_t,
\]

with \(y^{\text{res}}_t = W_o\sum_l \alpha_{tl}W_v h_{tl}\),
\(\alpha_t=\mathrm{softmax}(q(u_t)K(H_t)^\top/\tau)\), a scalar token gate, and
zero-initialized residual output/gate. The model starts exactly as gated linear;
the gate can open only if routing helps. The 39-run pilot matched parameters to
the baselines (~24.3–24.9k readout parameters).

The result is negative:

| Task | Gated | Attention | SRR r4 | SRR r8 | SRR r16 |
|---|---:|---:|---:|---:|---:|
| A5 block, len5120 | 21.1 | **67.5** | 9.5 | 26.0 | 4.1 |
| MQAR 16/16, p8 | 15.5 | **30.6** | 19.1 | 16.9 | 13.5 |

The gate opens (mean 0.69–1.00), so this is not a commitment failure. The
low-rank router itself is insufficient: SRR8 is only +4.9 over gated on A5 and
41.5 points below attention; the best MQAR SRR (r4) is +3.6 over gated but 11.5
below attention. Rank 16 is worse. A5 diagonal remains 1.7% for both gated and
SRR8. The current SRR is not a competitive cheap method. Cheap state-content
routing is not automatically enough; the readout needs more capacity or a
different routing mechanism.

**Closed-Leakage Initialization (CLI) is not yet the next step.** The checkpoint
analysis in Section 6.2 shows that the 19.1% → 66.7% cascade result is a
block-diagonal prior: the learned leakage gate stays closed (sigmoid
\(\approx 0.0004\)), so the cascade cross-slot path is unused. Low-rank leakage
would not be exercised. The immediate test is true hard-floor closure
(job 108511); a CLI method would need a mechanism that actually opens or forces
leakage and shows it is used.

### 7.4 Implications for matrix-state architectures

Modern matrix-state models (Mamba-2, GLA, DeltaNet, RWKV) choose diagonal, scalar, or low-rank transitions for hardware efficiency. Our results do not argue against that choice. They explain when a readout-side upgrade is worth it and when the transition is the binding constraint. A diagonal model that fails a tracking task will not be fixed by adding attention over its state; a block-dense or cascade model with a readout bottleneck can benefit from attention at a small parameter cost. The field’s hybrid designs—one or a few full-attention layers plus a cheap recurrence—are rational for the same reason: they add capacity where the recurrence cannot, rather than pretending the readout can do it.

---

## 8. Limitations

**Scale and data.** The study is tiny-scale and synthetic. It establishes a mechanism, not a language-model frontier. The models are 1–2 layers and ~100k–225k parameters; the tasks are MQAR and A5. A 10M–50M real-data study is future work.

**Seeds and optimization.** Three seeds per cell; several slot and cascade cells are seed-sensitive. The H2 attention readout fails on one seed at 24,708 and 32,768 but succeeds at 66,624; the cascade seed 1 fails at every leakage magnitude and LR. Checkpoints show the leakage gate stays closed, so the cascade is effectively block-diagonal; the seed failure is an optimization/readout issue, not a leakage issue. A full LR sweep is not included for every cell; SSM recall is known to be LR-sensitive.

**H2 query bridge.** The 12-run query bridge is complete. At 16 pairs / 0 distractors, gated wins at both 8 and 16 queries; attention does not reproduce the 16/16 advantage. This rules out query count as the sole explanation. The 16/0 sequences are also shorter than 16/16, so interference and total token budget are not fully separated; a matched-token control is future work.

**Slot geometry.** The slot ablation varies \(L\) and slot width together at fixed total state width. The L=4, d=32 result is a geometry effect, not a pure slot-count effect. A fully factorial geometry study is future work.

**Theory.** Proposition 1 is stated in the hard/zero-temperature limit with a proof sketch; a finite-temperature margin is not proved. Proposition 2 is a corollary of known circuit-complexity results, with precision assumptions. Proposition 3 is a supporting closure/stability result, not a strict separation. The theory notes need a formal proof review before submission.

**Efficiency.** Wall-clock numbers are end-to-end, tiny-scale, and unoptimized. The readout attention is not fused; the recurrence is a Python loop. The parameter and MAC counts are more robust than the wall-clock ratios.

**Method.** The SRR pilot is evaluated and negative: the gate opens but the low-rank router is far below full attention. The cascade block-init result is a block-diagonal prior, not learned leakage; CLI low-rank leakage is not yet evaluated. A cheap readout/method claim is not supported by this draft.

---

## 9. Conclusion

This paper separates two capabilities that are often conflated under “attention over state.” Attention over state strictly enlarges the readout class: it can select, route, and mix slots in a way that a state-independent linear readout cannot. But a readout is a fixed-depth post-processing of the state; it cannot increase the state-tracking class. The empirical dissociation is clean. Diagonal A5 stays at 1.7% with every readout; block-dense A5 with attention reaches 87.9% versus 40.0% linear; cascade A5 goes from 19.1% with random initialization to 66.7% with a block-diagonal prior (the learned leakage gate stays closed). On MQAR, attention readout is cheap and useful when the state contains competing associations, but it does not help on a trivial 16/0 state and is not rescued by rank or a larger slot count alone. The native L=4, d=32 geometry is the clean positive readout result; the diagonal state is the clean negative.

The practical lesson is not “attention over state is useless” or “attention over state is all you need.” It is: **spend on the transition when the task requires state tracking; spend on the readout when the state already contains the information and the readout is the bottleneck; check interference, commitment, and geometry before adding parameters.** The SRR pilot is negative; the next iteration is the transition-side CLI and a matrix-state integration, not a larger low-rank router.

---

## References

- Barrington, D. A. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in NC¹. *Journal of Computer and System Sciences*.
- Brandoit, T., et al. (2026). Length-independent state tracking under a parallel scan. arXiv:2609.32447.
- Cirone, N., et al. (2024). Theoretical foundations of deep selective state-space models. arXiv:2402.19047.
- Dao, T., and Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. *ICML*. arXiv:2405.21060.
- Delétang, G., et al. (2023). Neural networks and the Chomsky hierarchy. *ICLR*. arXiv:2207.02098.
- Dev, S., Sankar, A., and Varma, A. (2026). MS-GLA: Multi-scale gated linear attention. arXiv:2609.35664.
- Dubinin, A., Orvieto, A., and Effenberger, F. (2026). Improved state mixing in higher-order and block diagonal linear recurrent networks. arXiv:2602.12021.
- Ghodsi, A. (2025). How many heads make an SSM? arXiv:2512.15115.
- Gu, A., and Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
- Gu, A., Goel, K., and Ré, C. (2022). Efficiently modeling long sequences with structured state spaces. *ICLR*. arXiv:2111.00396.
- Jelassi, S., et al. (2024). Repeat after me: Transformers are better than state space models at copying. *ICML*. arXiv:2402.01032.
- Karami, M., Behrouz, A., Zhong, P., Pascanu, R., and Mirrokni, V. (2025). MS-SSM: Multi-resolution state-space models. arXiv:2512.23824.
- Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*. arXiv:2006.16236.
- Kimi Team. (2026). Attention residuals. arXiv:2603.15031.
- Merrill, W., Petty, J., and Sabharwal, A. (2024). The illusion of state in state-space models. *ICML*. arXiv:2404.08819.
- Merrill, W., and Sabharwal, A. (2022). The parallelism tradeoff: Limitations of log-precision transformers. arXiv:2207.00729.
- Okpekpe, D., and Orvieto, A. (2025). Revisiting associative recall in modern recurrent models. arXiv:2508.19029.
- Peng, B., et al. (2023). RWKV: Reinventing RNNs for the transformer era. arXiv:2305.13048.
- Peng, B., et al. (2025). RWKV-7 “Goose” with expressive dynamic state evolution. arXiv:2503.14456.
- Qian, Y., et al. (2026). DART: Attention over Mamba-2 chunk states. arXiv:2608.02032.
- Schlag, I., Irie, K., and Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*. arXiv:2102.11174.
- Schlag, I., Irie, K., and Schmidhuber, J. (2021). Going beyond linear transformers with recurrent fast weight programmers. *NeurIPS*. arXiv:2106.06295.
- Walker, B., et al. (2025). Structured linear CDEs: Maximally expressive and parallel-in-time sequence models. *NeurIPS*. arXiv:2505.17761.
- Yang, S., et al. (2024). Gated linear attention transformers with hardware-efficient training. *ICML*. arXiv:2312.06635.
- Yang, S., et al. (2025). Gated delta networks: Improving Mamba2 with the delta rule. *ICLR*. arXiv:2412.06464.
- Zeng, Y., et al. (2026). Depth-attention. arXiv:2606.05014.
- Zhu, Y., et al. (2026). Mixture-of-depths attention. arXiv:2603.15619.
- Arora, S., et al. (2023). Zoology: Measuring and improving recall in efficient language models. arXiv:2312.04927.

## Appendix A. Proof sketches

### A.1 Proposition 1

The scalar \(L=2\) proof is in Section 4.1. For \(L>2\), fix a query direction \(q\) and define \(f(H)=H_{i^*}\) with \(i^*=\arg\max_i \langle q,H_i\rangle\). A linear readout computes a fixed linear combination of the slots for each input; on an open region where the argmax is unique, equality with the selection function forces the linear weights to select that slot, and different regions force incompatible weights. Attention with \(K=V=I\), \(Q=q\), and \(\tau\to0\) selects the argmax. Ties are measure-zero and can be handled by a fixed tie-break. A finite-temperature version with an explicit margin is not proved; it is the natural strengthening.

### A.2 Proposition 2

The diagonal state update is TC⁰-computable (Merrill et al.). The readout is a fixed-depth circuit: a matrix product for Q/K/V, a softmax over \(L\) slots, and a value mix. With poly-precision and bounded logits, softmax is TC⁰-computable; matrix multiplication is TC⁰. Composition of TC⁰ functions is TC⁰. A5 is NC¹-complete (Barrington). If TC⁰ \(\neq\) NC¹, no TC⁰ model solves A5 for unbounded length. The general class version replaces TC⁰ with any class closed under composition with fixed-depth TC⁰ circuits.

### A.3 Proposition 3

Closure: if \(A,B\) are block upper-triangular with the same partition, then for \(i>j\), every term in \((AB)_{ij}=\sum_k A_{ik}B_{kj}\) is zero. Stability: \(\|A_tH_{t-1}\|_\infty\le\|A_t\|_\infty\|H_{t-1}\|_\infty\); induction gives the bound; row-wise L1 normalization implies \(\|A_t\|_\infty\le1\). Block-diagonal is the off-diagonal-zero special case.

---

## Appendix B. Additional tables

### B.1 A5 full transition sweep

| State | Readout | Params | len1280 | len2560 | len5120 |
|---|---|---:|---:|---:|---:|
| Block-dense | Attention | 100,480 | 100.0 | 100.0 | 87.9 |
| Block-dense | Linear | 100,412 | 71.5 | 53.1 | 40.0 |
| Cascade | Attention | 134,528 | 39.0 | 32.0 | 19.1 |
| Cascade | Linear | 134,460 | 47.1 | 40.9 | 35.4 |
| Diagonal | Attention | 66,432 | 1.7 | 1.7 | 1.7 |
| Diagonal | Linear | 66,364 | 1.7 | 1.7 | 1.7 |

### B.2 MQAR H1 paired gaps

| State | p8 | p16 | p32 | p64 | train |
|---|---:|---:|---:|---:|---:|
| Block-dense | +13.9 | +12.1 | +7.5 | +3.3 | +11.2 |
| Diagonal | −0.0 | −0.5 | −0.3 | −0.2 | −0.5 |

### B.3 H2 bridge per-seed p8

| Budget | Gated seeds | Attention seeds |
|---:|---|---|
| 24,708 | 21.0 / 12.1 / 12.2 | 44.7 / 10.1 / 40.1 |
| 32,768 | 23.0 / 19.5 / 12.1 | 18.6 / 11.7 / 32.8 |
| 66,624 | 32.4 / 25.5 / 12.5 | 29.2 / 41.7 / 41.1 |

### B.4 Cascade leakage per-seed at 5120

| Leakage logit | Seeds | Mean |
|---:|---|---:|
| −10 | 100.0 / 2.4 / 97.6 | 66.7 |
| −6 | 100.0 / 2.4 / 58.8 | 53.7 |
| −4 | 85.4 / 2.4 / 11.2 | 33.0 |

### B.5 Hybrid learned gate (offline checkpoints)

| Bias | Seed | Gate mean | Fraction open | Attention entropy | p8 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.537 | 0.562 | 0.004 | 27.3 |
| 0 | 1 | 0.353 | 0.318 | 0.018 | 27.0 |
| 0 | 2 | 0.621 | 0.655 | 0.013 | 23.6 |
| +2 | 0 | 0.664 | 0.718 | 0.057 | 34.3 |
| +2 | 1 | 0.653 | 0.718 | 0.005 | 29.6 |
| +2 | 2 | 0.821 | 0.852 | 0.014 | 38.0 |

---

## Appendix C. Reproducibility

**Code.** The tiny harness is in the supplementary repository. It implements MQAR, A5/S5/parity, copy, five state types (three used in the main experiments), eight readouts, sweeps, aggregation, figures, and tests. The readout input is the token encoder only; a regression test enforces it.

**Runs.** At the time of writing: 60 runs in the full study (job 102783), 93 in the follow-up (jobs 103960 + 105433), 51 controls (job 106160), 12 query-bridge runs (jobs 107089 + 107286), 39 SRR pilot runs (job 107340), 6 cascade-LR robustness runs (job 107996), and 6 hard-init controls (job 108248), totaling 267 completed runs.

**Artifacts.** Combined tidy data: `runs/combined_results/all_runs.csv`; summaries: `runs/combined_results/summary.csv`; control analysis: `runs/offline_analysis/controls_summary.md`; full results document: `research/results.md`.

**Hyperparameters.** MQAR: 20k steps, batch 64, LR 1e-3, cosine, 200 warmup; A5: 50k steps, batch 128, LR 1e-3, cosine, 200 warmup; 3 seeds. Models: \(d_{\text{model}}=128\), 1–2 layers, \(L=4\), \(d=32\), block size 4 or 8, learned initial state.

**Hardware.** 4×NVIDIA GTX 1080 Ti, 38 CPUs, 76 GB RAM per job; PyTorch 2.7.1+cu118, Python 3.12.15. Wall-clock is end-to-end and not optimized.

---

## Appendix D. Draft status and update checklist

**[DONE] Query bridge (jobs 107089 + 107286).** 16 pairs / 0 distractors, 8 vs 16 queries, 24,708 budget. Gated wins at both query counts; attention does not reproduce the 16/16 advantage. The interference/sequence-length caveat is in Section 8.

**[DONE] SRR pilot (job 107340).** 39 runs. Negative: gate opens (0.69–1.00) but SRR r8 is only +4.9 over gated on A5 and 41.5 below attention; MQAR r4 is +3.6 over gated and 11.5 below attention. The design is reported in Section 7.3, not as a method claim.

**[DONE, CAVEATED] Leakage-init \(-20/-30\) (job 108248).** Mean 35.1% (99.8 / 2.4 / 3.0), identical for both; the implementation still floored cross logits at \(-10\), so this only changed the gate gradient. **[RUNNING] True hard floor \(-30\) (job 108511).** A separate `cascade_leakage_floor` now closes cross-slot logits to \(-30\). The block-diagonal prior remains seed-fragile; CLI is premature until this lands.

**[OPTIONAL] Matched-token 16/0 control.** The 16/0 query bridge is shorter than 16/16; a matched-token run would separate interference from total sequence length/token budget.

**Before submission.** (1) Replace this appendix with a short “reproducibility” note. (2) Add any method results. (3) Run a formal proof review of Propositions 1–3; replace “proof sketch” with full proofs or weaken the claims. (4) Run a final adversarial review with the five-dimension checklist. (5) Update the abstract so every number is supported by the final tables. (6) Add the exact job IDs and archive paths.

---

## Appendix E. Claim–evidence map and self-review

### E.1 Claim–evidence map

| Claim | Evidence | Status |
|---|---|---|
| Attention strictly enlarges the readout class at fixed state | Proposition 1, scalar/general proof sketch; slot-selectivity experiments | Supported for the hard/zero-temperature case; finite-temperature version pending |
| The readout cannot increase the state-tracking class | Proposition 2, TC⁰ composition corollary | Supported as a corollary; formal proof review needed |
| Diagonal A5 is insensitive to the readout | 1.7% with attention and linear at 1280/2560/5120 | Supported |
| Block-dense A5 benefits from attention | 87.9% vs 40.0% at 5120 | Supported |
| Cascade attention is optimization-limited | 19.1% random vs 66.7% block-init; leakage magnitude control | Supported, one seed still fails |
| Attention readout is cheap at 16 queries | +16.5 p8 at 24,708; +1.9% params at 66,624; wall ~same | Supported |
| The attention advantage is interference-dependent | 16/16 bridge +16.5; 16/0 query bridge −4.7 at 16 queries; gated unchanged 15.1 vs 15.3 | Supported; token-budget caveat |
| Rank alone does not close the gap | rank-64 12.2% vs attention 37.6% at p8 | Supported |
| Native L=4, d=32 is a sweet spot | 88.0% vs 34.9/55.7/10.7/37.4 other geometries | Supported, geometry confound noted |
| Hybrid bias +2 recovers most attention gain | 34.0 vs 26.0 at p8; gate analysis | Supported |
| Low-rank SRR matches full attention cheaply | A5 r8 26.0 vs attention 67.5; MQAR r4 19.1 vs 30.6; gate open | Not supported; negative result |
| Readout is \(O(TL)\), not \(O(T^2)\) | Architecture; no sequence attention | Supported by construction |

### E.2 Five-dimension self-review

**Contribution.** The paper gives a clean conceptual separation, a corollary limit, and a controlled dissociation with a surprising cascade-initialization result and an interference boundary. It is a mechanism paper, not a SOTA method. **Pass for TMLR; main-conference extension conditional on the SRR/CLI law.**

**Writing clarity.** Terminology is stable (readout vs recurrence, state-tracking vs readout class); tables and figures are self-contained. The H2 bridge correction is explicit. **Needs revision:** the draft is long; the theory and experiments can be tightened; the pending markers must be removed before submission.

**Experimental strength.** 267 runs, 3 seeds, paired controls, parameter budgets, per-seed tables. The main effects are large and consistent. **Needs revision:** fixed LR, no real LM, seed variance in slots/cascade; a matched-token 16/0 control is still missing.

**Evaluation completeness.** The readout families, state types, rank, slots, cascade init, hybrid, efficiency, query bridge, cascade LR robustness, hard-init controls, and SRR pilot are covered. **Needs new experiment:** true hard-floor closure (running), CLI low-rank leakage if the gate can be exercised, and a formal proof review.

**Method design soundness.** The diagnostic is practical; the paper does not overclaim a method. The SRR pilot is negative and clearly reported; CLI low-rank leakage is not evaluated. **Pass for the mechanism claims; no method claim is made.**
