# Frozen peak-memory model specification

**Math rigor verdict: SOUND for the frozen allocated-memory predictor.** An independent CPU transcription reproduced every stage byte count for the anchor and held-out matrix. The [numbers lock](numbers_lock.json) verifies the archived forecasts and seven offsets. Tensor sizes are analytical, stage overlap terms are lifetime approximations, and the stage offsets are calibrated residuals. The model predicts PyTorch peak allocated bytes. Reserved bytes and hardware capacity remain measured quantities.

## Unified notation

Scalars are italic. Bold lowercase is reserved for vectors, bold uppercase for tensors, and calligraphic symbols for sets or ordered event collections. Uppercase scalar dimensions are unbolded. Unless an expression is explicitly converted, every memory quantity below is in bytes.

| Symbol | Domain / shape | Meaning | First section |
| --- | --- | --- | --- |
| $\mathcal S,\ \mathcal E_s,\ \mathcal I$ | Ordered stage labels, event collections, calibration records | Six stages in implementation order, events of each stage, five anchor arms | 4 |
| $F,f,j$ | Positive integers, with $f\le F$ | Chunk cap, current frame count, consumed-frame cursor | 4 |
| $t$ | Nonnegative seconds | Question cutoff in replay schedule | 4 |
| $B,p_0,c,\ell$ | Nonnegative integers | Visual-slot budget, fixed prefix slots, persistent stream slots, next stream logical position | 4 |
| $u,q,k,r$ | Nonnegative integers | Incoming forward cache length, new tokens in this forward, expanded cache length, retained stream slots | 4 |
| $Q,i,n$ | Nonnegative integers | Tokenized question length, zero-based decode-forward index, rows projected to vocabulary | 4 |
| $L,H,H_{\mathrm{kv}},d_h,d,d_{\mathrm{ff}},V$ | Positive integers | Decoder depth, query heads, KV heads, head width, decoder hidden width, MLP width, vocabulary size | 4 |
| $W,\kappa,U$ | Bytes, bytes per slot, bytes per MiB | Fixed resident weights, FP16 KV cost per slot across layers, binary unit divisor | 4 |
| $\mathbf x_{\mathrm{pos}},\mathbf X_{\mathrm{vis}},\mathbf K,\mathbf V$ | $[c]$, $[f,729,1152]$, $[1,H_{\mathrm{kv}},c,d_h]$ each for the last pair | Per-layer positions, vision state, per-layer key and value tensors | 4 |
| $\sigma_{\mathrm{log}},\sigma_{\mathrm{cap}}$ | Binary scalars | Last-row visual logits and pre-norm capture flags | 4 |
| $J,P,P',P_{\max},b,g$ | Nonnegative integers | Unique rotary table pairs, previous and updated row capacities, largest logical position, copies rebuilt so far, forward logical start | 4 |
| $\rho,\mu_0,\mu_1,\mu_{\mathrm{co}}$ | Byte-valued functions | Position storage, raw and aligned attention masks, coexisting mask storage | 4 |
| $\alpha,\beta,\lambda,\gamma$ | Byte-valued functions | Attention, MLP, output projection and rotary growth transients | 4 |
| $x,a,z,y,m_v$ | Bytes | Pixels, one vision state, unpooled projection, pooled projection, one vision MLP expansion | 4 |
| $\operatorname{Base}(h),\ \operatorname{Forward}(u,q,g,o,n;P)$ | Byte-valued functions | Resident base for $h$ table rows and forward peak including the live input overhead $o$ | 4 |
| $m_{s,\tau},P_\star$ | Bytes, rows | Uncalibrated per-event memory candidate and row capacity at the largest logical position | 4 |
| $A_s,b_s,\delta_s,\widehat M_s,\widehat M$ | Bytes for $b_s$; MiB for all others | Measured stage peak, uncalibrated maximum, calibrated offset, predicted stage peak, predicted end-to-end peak | 4 |
| $A_{\mathrm{replay}},\delta_{\mathrm{base}},\widehat M_{\mathrm{base}},\widehat s$ | MiB for memory quantities, stage label for $\widehat s$ | Measured lean peak, baseline offset, naive baseline, first predicted maximizer | 4 |

Prefix slots are $p_0$. The statistical $p$-value appears only in the benchmark analysis. The unbolded scalar $V$ is vocabulary size. The bold uppercase $\mathbf V$ is a per-layer value tensor.

## Code-to-equation trace

| Frozen source block | Runtime path and audit interpretation |
| --- | --- |
| [Backbone constants and KV bytes](../scripts/streaming_memory_model.py#L22) | The worker enforces one fully resident FP16 backbone and fused scaled dot-product attention. Persistent data are weights, two cache tensors per decoder layer, position IDs, and rotary tables. [Worker load checks](../scripts/streaming_memory_worker.py#L63) |
| [Replay initialization and forward envelope](../scripts/streaming_memory_model.py#L91) | Initial rotary capacity and sharing reflect the rotary patch. The worker's aligned-mask wrapper copies only when the stride is unsuitable. The modeled temporary counts summarize liveness and backend behavior rather than allocator events. [RoPE patch](../inference/llavaov_hermes.py#L49) · [Mask wrapper](../scripts/streaming_memory_worker.py#L78) · [Pinned Qwen2 attention and causal mask](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/qwen2/modeling_qwen2.py) |
| [Vision and projection](../scripts/streaming_memory_model.py#L123) | The native path requests hidden states and selects one, while capture extracts the encoder output with hidden-state collection disabled after validation. Projection precedes pooling. The first parity check and warm-up occur outside the measured replay. [Capture](../inference/llavaov_hermes.py#L390) · [Vision and projector](../inference/llavaov_hermes.py#L433) · [Worker warm-up](../scripts/streaming_memory_worker.py#L188) · [Pinned SigLIP](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/siglip/modeling_siglip.py) · [Pinned pooling](https://github.com/huggingface/transformers/blob/66bc4def9505fa7c7fe4aa7a248c34a026bb552b/src/transformers/models/llava_onevision/modeling_llava_onevision.py#L464) |
| [Visual prefill](../scripts/streaming_memory_model.py#L139) | The model moves pixels to the accelerator, keeps pooled embeddings and the input cache during the forward, and commits the returned cache afterward. The last-row projection wrapper applies only to visual ingestion. [Visual encode](../inference/llavaov_hermes.py#L457) · [Logit restriction](../scripts/run_siglip_vision_diagnostic.py#L80) |
| [Compression and position update](../scripts/streaming_memory_model.py#L143) | FIFO keeps the prefix and most recent visual slots. Pruning clones prior positions and uses gather operations for old and new cache state. Compaction recalculates rotary terms and rerotates retained keys. The dense HERMES scoring probe is a separate diagnostic. [FIFO override](../scripts/profile_streaming_gate0.py#L254) · [Worker invocation](../scripts/streaming_memory_worker.py#L200) · [Position compaction](../inference/llavaov_hermes.py#L205) · [Scoring probe](../scripts/streaming_memory_worker.py#L314) |
| [QA prefill and decode](../scripts/streaming_memory_model.py#L151) | QA keeps the persistent streaming cache, builds a query-local cache and transitions from full question logits to one row per decode forward. Final-token early stop makes the fixed forecast loop an upper schedule, so rotary capacity after a question can be conservative. QA positions are truncated before later ingestion while the grown rotary table persists. [QA allocation and truncation](../inference/llavaov_hermes.py#L834) · [Fixed worker cap](../scripts/streaming_memory_worker.py#L210) |
| [Predictions, tie handling and calibration](../scripts/streaming_memory_model.py#L163) | Stage maxima receive their own median-error offsets. The naive comparator uses the configured budget even if a particular prefix has not filled it. Classification ties resolve by the first stage in implementation order. [Archived verification](../scripts/lock_paper_numbers.py) |

## Exact frozen recurrences and candidates

These equations describe the single-stream batch size and pinned geometry used by the experiment. Set $d=Hd_h$, $\kappa=4LH_{\mathrm{kv}}d_h$, $U=2^{20}$, and $J=1$ for shared tables or $J=L$ otherwise. The factor four in $\kappa$ accounts for keys, values and two bytes per element. $\rho(s)=8Ls$ is the per-layer position storage. The base term uses a total of $h$ stored table rows across all pairs.

$$
\operatorname{Base}(h)=W+4d_h h+2Ld_h+8\cdot729,\qquad
P_0=32768,\qquad (c,\ell,j)_0=(p_0,p_0,0).
\tag{1}
$$

For a forward at logical start $g$ with $u$ old slots and $q$ new tokens, set $k=u+q$ and $P'=\max(P,g+q)$. The extra mask width models the pinned causal-mask path. The aligned form rounds to a stride suitable for the fused backend.

$$
\begin{aligned}
(\mu_0,\mu_1)&=
\begin{cases}
(2q(k+1),\,16q\lceil(k+1)/8\rceil),&q>1,\ u>0,\\
(0,0),&\text{otherwise},
\end{cases}\\
\mu_{\mathrm{co}}&=\mu_1+\mathbf 1_{\mu_0\ne\mu_1}\mu_0,\\
\alpha&=4qd+4kd+\mu_1,\qquad
\beta=4qd+6qd_{\mathrm{ff}}+\mu_1,\\
\lambda&=6Vn,\qquad \gamma=d_h(16P'+4P).
\end{aligned}
\tag{2}
$$

The single-frame and single-token byte coefficients follow the pinned FP16 model and position-ID dtype. The fixed resident addends and overlap multiplicities are the registered approximation. The six bytes per logit account for the modeled overlap of half-precision projection and single-precision logits. The additional growth candidate accounts for the old and rebuilt table pairs during serial replacement. Define $\operatorname{Forward}$ as the maximum over the regular forward candidate and the growth candidates when $P'>P$. Every call updates $P\gets P'$ after evaluation.

$$
\begin{aligned}
\operatorname{Forward}(u,q,g,o,n;P) = \max\biggl(&
\operatorname{Base}(JP')+o+\max(\alpha,\beta,\lambda,\mu_{\mathrm{co}}),\\
&\left.\left\{
\operatorname{Base}\bigl(bP'+(J-b)P\bigr)+o+\alpha+\gamma
\right\}_{b=1}^{J}\right|_{P'>P}\biggr).
\end{aligned}
\tag{3}
$$

For each cutoff $t$, while $j<\lceil t/2\rceil$ take $f=\min(F,\lceil t/2\rceil-j)$ frames, and set $q=196f$. This corresponds to the half-frame-per-second worker schedule. The spatial and channel constants are the registered geometry. Before chunk prefill, record vision and projection candidates with $\operatorname{Base}(JP)$ evaluated at the current $P$.

$$
\begin{aligned}
x&=2f\cdot3\cdot384^2, & a&=2f\cdot729\cdot1152,& m_v&=2f\cdot729\cdot4304,\\
y&=2qd, & z&=2f\cdot729d.
\end{aligned}
\tag{4}
$$

$$
m_{\mathrm{vision}}=\operatorname{Base}(JP)+\rho(c)+\kappa c+x+
\max\left(\left[25(1-\sigma_{\mathrm{cap}})+2\right]a+2m_v,\,
(28-26\sigma_{\mathrm{cap}})a\right).
\tag{5}
$$

$$
m_{\mathrm{proj}}=\operatorname{Base}(JP)+\rho(c)+\kappa c+x+
(28-27\sigma_{\mathrm{cap}})a+\max(2z,z+y).
\tag{6}
$$

$$
m_{\mathrm{chunk}}=\operatorname{Forward}\!\left(c,q,\ell,
\rho(c)+x+y+\kappa(c+k),\; q(1-\sigma_{\mathrm{log}})+\sigma_{\mathrm{log}}; P\right),
\qquad k=c+q.
\tag{7}
$$

After chunk prefill advance $\ell\gets\ell+q$. Set $r=\min(k,p_0+B)$. The reset flag is true only if $k>r$ and $\ell-1>31744$. Evaluate compression with the post-prefill $P$. Then set $c\gets r$, $j\gets j+f$, and set $\ell\gets r$ only on reset.

$$
\begin{aligned}
m_{\mathrm{comp}}={}&\operatorname{Base}(JP)+\kappa k+\rho(k)\\
 &+\mathbf 1_{k>r}\bigl[\kappa r+\rho(k)+2\rho(r)
 +\mathbf 1_{\ell-1>31744}\,2r(d+12d_h+3H_{\mathrm{kv}}d_h)\bigr].
\end{aligned}
\tag{8}
$$

For each question, $Q$ is the count from the frozen tokenizer schedule. QA forwards grow the rotary capacity without committing the question-local cache to the persistent stream. The first decode step can overlap the whole prefill logits tensor. The forecast evaluates every step below the registered cap even when observed generation stops early.

$$
m_{\mathrm{pre}}=\operatorname{Forward}\!\left(c,Q,\ell,
\rho(c+Q)+8Q+2Qd+\kappa(2c+Q),\;Q;P\right).
\tag{9}
$$

$$
\begin{aligned}
u&=c+Q+i,\
m_{\mathrm{dec},i}
 &=\operatorname{Forward}\!\left(u,1,\ell+Q+i,
 \rho(u+1)+8+2d+\kappa(c+2u+1)
 +4V\begin{cases}Q,&i=0,\\1,&i>0,\end{cases}\!,\;1;P\right),\
 &\hspace{3em} i\in\{0,\ldots,15\}.
\end{aligned}
\tag{10}
$$

For each stage set $b_s=\max(\{0\}\cup\{m_{s,\tau}:\tau\in\mathcal E_s\})$, including every event from the replay. The seven residual offsets use only the five arms on the calibration clip and zero-offset forecasts. The calibrated values are rendered from the lock in [Table 2](tables/tab2_calibration.tex), keyed by `merged.calibration_offsets_mib`. The calibration identifier and model scope are stored alongside the offsets.

$$
\delta_s=\operatorname{median}_{e\in\mathcal I}\bigl(A_{s,e}-b_{s,e}/U\bigr),
\qquad
\delta_{\mathrm{base}}=\operatorname{median}_{e\in\mathcal I}
\bigl(A_{\mathrm{replay},e}-[W_e+\kappa_e(p_{0,e}+B_e)]/U\bigr).
\tag{11}
$$

$$
\widehat M_s=b_s/U+\delta_s,\qquad
\widehat M=\max_{s\in\mathcal S}\widehat M_s,\qquad
\widehat s=\arg\max_{s\in\mathcal S}\widehat M_s,
\qquad
\widehat M_{\mathrm{base}}=[W+\kappa(p_0+B)]/U+\delta_{\mathrm{base}}.
\tag{12}
$$

## Peak-memory complexity

Let $P_\star=\max(32768,P_{\max}+1)$ cover allocated table capacity under the forecast schedule. Treat the prefix, maximum question length, decode cap, vision geometry and dtype as fixed. Write $d_{\mathrm{ff}}=O(d)$ and $H_{\mathrm{kv}}d_h\le d$ to express the final upper bounds using decoder dimensions. Both arms retain $O(L(B+F)(H_{\mathrm{kv}}d_h+1))$ for original and expanded KV with position traces. Chunk attention and aligned causal-mask temporaries contribute $O((B+F)d+F(B+F))$. Compression and rotary rebuild add sequential working storage already bounded by the cache and rotary terms. QA retains $O(V)$ with fixed question length, including prefill logits in both arms. This is allocated-memory scaling for the fused-attention replay, with model weights shown explicitly.

| Memory term | Native | Full stack |
| --- | --- | --- |
| FP16 weights and persistent state | $O(W+L(B+F)(H_{\mathrm{kv}}d_h+1))$ | Same |
| Peak rotary tables and rebuild | $O(LP_\star d_h+Ld_h)$ | $O(P_\star d_h+Ld_h)$, preserving the frozen per-layer small-buffer allowance |
| Vision intermediates | $O(F)$ at fixed tower geometry, with a depth-dependent retained-state factor | $O(F)$ with capture removing that factor |
| Visual logits plus question logits | $O(FV+V)$ | $O(V)$ |
| Decoder activation, mask and compression envelope | $O((B+F)d+F(B+F))$ | Same |

$$
\begin{aligned}
O(M_{\mathrm{native}}) &= O\bigl(W+L(B+F)d+LP_\star d_h+F(B+F)+FV\bigr),\\
O(M_{\mathrm{stack}}) &= O\bigl(W+L(B+F)d+P_\star d_h+F(B+F)+V\bigr).
\end{aligned}
\tag{13}
$$

The envelope excludes the separate dense scoring probe. The approximations and fitted constants remain specific to the pinned replay, and the limits of the half-precision storage and fused-attention paths must stay explicit.

## Prospective screening

Algorithm 1 in the manuscript uses the same state recurrences and frozen offsets. It adds a decision layer over Eq. (12), with usable target capacity $C_{\mathrm{dev}}$ and a user-supplied safety allowance $m_{\mathrm{safe}}$, both in MiB. An unsupported runtime or schedule, or unknown usable capacity, abstains. A supported forecast above capacity is projected to exceed capacity. For remaining cases, unknown allocator headroom, an invalid margin, or an estimate plus allowance at or above usable capacity triggers abstention. A supported forecast strictly below capacity after the known allowance is labeled projected safe. The label is conditional and is not an OOM guarantee. The archived experiment evaluates Eq. (12) with frozen offsets. The companion `scripts/screen_streaming_config.py` implements Algorithm 1 without fitting a reserve margin. Its CPU tests in `scripts/test_screen_streaming_config.py` compare the forecast pair with every archived sweep prediction at each reference capacity and exercise both sides of each decision boundary. The caller certifies runtime support, schedule completeness and known headroom. An unsupported or incomplete input returns no forecast. Exceedance precedes an allowance check. Zero is a valid allowance only with known headroom and still requires strict slack.

## Proposition 1 — derivation for allocated bytes

**Domain.** Use Eqs. (1)–(10) with fixed flags, no table growth ($P'=P$), positive retained length $c$, visual $q=196f>1$, fixed $Q,i$ and fixed geometry. Compare visual input and QA stream states of the same length. The affine extension is a comparison of expressions, not a claim that a bounded rotary table or finite clip supports unbounded $c$.

1. Set $k=c+q$ and $r=(-(k+1))\bmod 8$. Along a fixed residue, $\mu_0=2q(k+1)$ and $\mu_1=\mu_0+2qr$. Slopes below are differences over eight slots divided by eight. Across residues a mask copy can appear or disappear.
2. The table and weight base is constant. Vision adds $\rho(c)+\kappa c$, giving $\kappa+8L$. Chunk prefill adds $\rho(c)+x+y+\kappa(c+k)$, giving $2\kappa+8L$ before the transient maximum. The attention branch adds $4d+2q$, the MLP $2q$, and the fixed logit projection zero. Mask coexistence adds $2q$ for $r=0$ and $4q$ otherwise.
3. With $u=c+Q+i$, decode adds $\rho(u+1)+\kappa(c+2u+1)$ and terms independent of $c$. The single-token mask vanishes. Decode attention adds $4d$ per slot and eventually exceeds constant projection and MLP terms. Thus $D=3\kappa+8L+4d$. Relative to vision the gap is $2\kappa+4d$. Relative to chunk attention, unaligned coexistence, aligned coexistence or MLP, and projection the respective gaps are $\kappa-2q,\ \kappa+4d-4q,\ \kappa+4d-2q,\ \kappa+4d$. Symbolic differentiation of the expanded branches with SymPy gave these same differences.
4. For the vision and chunk competitors above, the smallest gap is positive iff $\kappa>\max(2q,4q-4d)$. Write each competing line as $s_{jr}c+b_{jr}$ and the decode attention line as $Dc+b_D$. Intercepts include $U\delta_s$ for calibrated comparisons. With saturated $c=p_0+B$, a sufficient integer onset is $\max(1,1+\lfloor\max_{jr}(b_{jr}-b_D)/(D-s_{jr})-p_0\rfloor)$. This is finite and conservative since the maximizing residue may be infeasible at that budget. Decode is at least its attention line. Equal slopes require intercept analysis. This result says nothing about reservation, other contenders or the availability of a saturated event.
5. At one common visual event let $T$ be the transient maximum from Eq. (5). Subtract the common base, pixels, positions and stream KV. For one logit row vision wins strictly over chunk iff $T>y+\kappa(c+q)+\max(\alpha,\beta,6V,\mu_{\mathrm{co}})$. Add $U(\delta_{\rm vision}-\delta_{\rm chunk})$ to the left for a calibrated comparison of that event. Different maximizing events require the full recurrence. Capture reduces $T$ whereas increasing decoder width and KV cost raises the right side.

**Remaining stages in Proposition 1.** Projection has the same slope as vision because its feature dimensions are fixed. Compression before eviction has slope $\kappa+8L$ in incoming length. On the saturated eviction branch $r=c$ the two KV copies and four position arrays give $2\kappa+32L$. Reset adds $D_r=2(d+12d_h+3H_{\rm kv}d_h)$. Hence decode attention dominates both eviction branches in slope if $\kappa+4d>24L+D_r$. For QA prefill replace $q$ by $Q$ in the chunk slopes. Its strict slope test is $\kappa>\max(2Q,4Q-4d)$. The sufficient onset above extends to the enlarged competitor set under these conditions. Its affine continuation does not assert that a particular finite schedule visits every branch. The numerical QA values in `4.4 are ceilings across prompt lengths and operator branches, not measured derivatives.

### Post hoc numerical verification

`handoff_scan` in `scripts/lock_paper_numbers.py` evaluates the unmodified predictor with the prepared schedule and frozen offsets. It tests every positive budget through the last sampled frame count times the visual width. Larger budgets cannot cause additional eviction. The ordered maximum includes all stages, compactions and table growth. These transitions are CPU forecasts, not interpolated observations or additional validation cells. The following rows transcribe the generated `handoffs` records. V denotes vision, C chunk prefill and D QA decode.

| Scale | Frame cap | Visual q | Minimum slope gap (bytes/slot) | Full-stack winner from each budget |
|---|---:|---:|---:|---|
| 0.5b | 8 | 1568 | 9152 | 1 V, 3625 C, 4529 D |
| 0.5b | 16 | 3136 | 3328 | 1 V, 5923 C, 16330 D, 16331 C, 16335 D |
| 7b | 8 | 1568 | 54208 | 1 C, 3774 D |
| 7b | 16 | 3136 | 51072 | 1 C, 8904 D |

For the larger checkpoint at the larger frame cap, the sustained change falls between the two measured budgets in Table 5. At the smaller checkpoint the isolated D interval shows why binary search on a monotonic winner is unsafe. The smaller frame cap on the larger checkpoint is a forecast-only combination.

| Scale at full chunk cap | Budget | Vision minus chunk, logits alone (MiB) | Vision minus chunk, stack (MiB) |
|---|---:|---:|---:|
| 0.5b | 784 | +731.683 | +90.960 |
| 0.5b | 4000 | +674.759 | +34.037 |
| 7b | 784 | +261.796 | -378.926 |
| 7b | 4000 | +66.685 | -574.038 |

The sign changes across scales only for the full stack. The logits-only comparison retains all tower states. Short-budget stage contrasts refer to the full chunk cap and cannot be generalized to every cap.
