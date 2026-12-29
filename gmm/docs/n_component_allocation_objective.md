# N-Component Allocation Objective (gmm scheduler)

**Status:** design deliverable (task8, target AC-4). This is the formal objective the
N-component allocator (task9–task12) implements. It reflects user decision **DEC-6** — reuse
gmm's existing shadow-price / expected-queue-square (clear-time) objective as the cross-component
numeraire so heterogeneous GPU-memory (KV cache vs. vector index vs. other elastic consumers) is
commensurable — and the mandatory safety invariants (release-before-grow; no double-claimed
slack; atomic-monolith components admitted as fixed `{0, full}` reservations in the MVP).

**Provenance:** produced through the plan's required `analyze` route (`/humanize:ask-codex`,
gpt-5.5:high) grounded in the existing pairwise code (`gmm/gmm/runtime_scaling.py`
`_objective` / `_shadow_price` / `_transfer_score` / `_solve_transfer` / `_transfer_bounds`, the
`len(observations) != 2` gates, `_SHADOW_PRICE_QUANTUM_BYTES = 256 MiB`; the
`RuntimeScalingExecutor` release-before-grow path; `gmm/gmm/types.py` `MemoryConfig` and
`CapabilityProfile` granularity). The raw analysis is archived under
`.humanize/skill/.../output.md`.

---

## Specification: N-Component GPU-Memory Allocation Objective

### Scope and Sign Convention

This generalizes the pairwise shadow-price scheduler in `gmm/gmm/runtime_scaling.py` to N active
components, using the current shadow-price objective as the shared numeraire: a byte assigned to
KV cache, vector-index GPU memory, or any other elastic GPU-memory consumer is valued through the
same unit — reduction in expected queue-square / clear-time pressure over the scheduler control
horizon.

The code-facing `_objective(obs, candidate_budget)` returns a **minimized per-component cost**.
Define:

- `C_i(b_i)` — code-facing cost for component `i`, equivalent to the existing `_objective(obs_i, b_i)`.
- `U_i(b_i) = -C_i(b_i)` — utility / welfare used by the design objective.
- `J(b) = sum_i U_i(b_i) = -sum_i C_i(b_i)` — global utility.
- Shadow price `p_i(b_i) = dU_i/db_i = -dC_i/db_i`.

An **improvement** is equivalently a strict decrease in total expected queue-square / clear-time
cost `sum_i C_i`, or a strict increase in `J`. Implementation variables that keep the existing
`_objective` naming continue to treat lower scores as better.

### 1. Per-Component Utility and Common Marginal-Value Source

For each active elastic component `i`, the scheduler observes: current elastic budget `b_i`,
pending queue count, in-flight/running counts, arrival rate `lambda_i`, throughput/service-rate
estimate `mu_i`, latency-derived backlog, current used and preallocated bytes, lower/upper budget
bounds, and learned memory-sensitivity terms (`beta_i`, `budget_value_per_quantum_i`,
`shrink_cost_per_quantum_i`). Let `q = 256 MiB`.

Base shadow-price model:

```
C_i(b)      = m_i(b)^2 + variance_i(b)
m_i(b)      = max(0, effective_pending_i + H*(lambda_i - service_i(b)) + eviction_penalty_i(b))
service_i(b)= max(0, throughput_i + beta_i*(b - b_i_current))
variance_i(b) = H*(lambda_i + service_i(b))  if m_i(b) > 0 else 0
```

V1 clear-time pressure model (used when `shadow-price-v1` is selected — the current donor-pressure
path):

```
delta_q = (b - b_i_current)/q
pressure_i(b) = max(0, queue_pressure_i - delta_q*budget_value_per_quantum_i)   if delta_q >= 0
pressure_i(b) = queue_pressure_i + (-delta_q)*shrink_cost_per_quantum_i          if delta_q < 0
# if b < used_i + prealloc_i, add eviction cost in clear-time seconds:
pressure_i(b) += eviction_penalty_requests_i(b) / service_rate_i
C_i(b) = pressure_i(b)^2 + variance_seconds_i * log1p(relative_backlog_i)
```

Then `U_i(b) = -C_i(b)` and `p_i(b) = -dC_i/db` is the marginal utility of one additional byte,
in expected queue-square / clear-time improvement per byte. Because all components are scored by
the same `C_i` family, heterogeneous memory is commensurable under DEC-6.

**Assumptions required by the solver:** `U_i` is nondecreasing over the feasible elastic interval
(more memory never reduces utility); `U_i` is concave (or approximately concave after
quantization) so marginal value does not increase with more memory; equivalently `C_i` is
nonincreasing and convex; shadow prices are nonnegative and nonincreasing in `b`. Nonconcave local
telemetry artifacts are handled conservatively by discrete objective evaluation — only accept moves
whose evaluated total cost strictly decreases.

### 2. Global Objective and Decision Variables

Let `E = { i | caps_i.granularity == ELASTIC_BLOCK and component is active }`. The decision
variable is the elastic budget vector `b = (b_i)_{i in E}`.

```
maximize   J(b)      = sum_{i in E} U_i(b_i)
equiv.     minimize  C_total(b) = sum_{i in E} C_i(b_i)
```

A round proposing `b'` is admissible only if `J(b') > J(b) + eps` (equivalently
`C_total(b') < C_total(b) - eps`), where `eps >= 0` avoids float-noise churn. `eps = 0`
corresponds to the existing "accept only if `best_score < base_score`".

### 3. Constraints

Partition components into `E` (elastic-block, continuously adjustable in quanta), `A`
(atomic-monolith, feasible set `{0, full_size_i}`), and `F` (pinned/fixed reservations outside the
elastic solver).

Per elastic component `i`:

```
min_guarantee_i <= b_i <= expand_ceiling_i
min_guarantee_i = handle.memory_config.min_guarantee
expand_ceiling_i = min(handle.memory_config.max_limit, connector.get_expand_ceiling())
# fall back to max_limit if get_expand_ceiling() fails or is nonpositive
```

Pinned floors are hard lower bounds and must not be shrinkable by the solver. Atomic-monolith
components have feasible set `{0, full_size_i}` and, in the MVP, are **not optimized continuously**
— each active atomic component is a fixed reservation:

```
R_atomic   = sum_{a in A_active} full_size_a
B_elastic  = B - R_atomic - R_fixed
sum_{i in E} b_i = B_elastic
# equivalently: sum_i b_i + sum_a full_size_a + R_fixed = B
```

Reject/suppress any plan if `B_elastic < sum_i min_guarantee_i`, any budget violates bounds, any
receiver exceeds `expand_ceiling_i`, or any donor shrink crosses `min_guarantee_i` / a pinned floor.

### 4. Greedy Quantum-Auction / Water-Filling Solver

All candidate changes are integer multiples of `q = 256 MiB` (final executor clamping may reduce a
move below the request only if the remainder is still `>= _MIN_EFFECTIVE_ADJUSTMENT_BYTES`).

```
receiver marginal value: p_i^+(b_i) = U_i(b_i+q) - U_i(b_i) = C_i(b_i) - C_i(b_i+q)
donor marginal loss:     p_i^-(b_i) = U_i(b_i) - U_i(b_i-q) = C_i(b_i-q) - C_i(b_i)
```

`i` is receiver-feasible if `b_i + q <= upper_i`; donor-feasible if `b_i - q >= lower_i` and donor
guards allow the shrink. Greedy quantum auction:

1. Start from the current feasible vector `b`.
2. Donor `d` = argmin over donor-feasible components of `p_d^-(b_d)`.
3. Receiver `r` = argmax over receiver-feasible components of `p_r^+(b_r)`.
4. If `p_d^-(b_d) + eps < p_r^+(b_r)`: move one quantum (`b_d -= q; b_r += q`); record `(d, r, q)`.
5. Repeat until no receiver's next-quantum value exceeds any donor's next-quantum loss by more than
   `eps`, or a per-round step cap is reached.

The multi-donor/multi-receiver round is the repeated primitive, producing transfers
`T = {(d_k, r_k, x_k)}`. Implement with a donor min-heap keyed by `p_i^-` and a receiver max-heap
keyed by `p_i^+`; after each move, recompute the affected marginals and reinsert if still feasible.

**Optimality claim.** For separable concave `J(b) = sum_i U_i(b_i)` over a fixed conserved byte
pool and integral quanta, the greedy quantum auction reaches the optimal *quantized* allocation;
relative to the continuous optimum it is optimal up to one quantum per active boundary (no feasible
one-quantum transfer improves `J`, and non-boundary components have marginal prices equalized
within the quantum tolerance).

**Proof sketch.** Each `U_i` concave ⇒ each component's discrete marginal-value sequence is
nonincreasing in budget. The global problem is separable concave resource allocation over identical
quanta; the optimum assigns quanta to the highest available marginal-utility slots subject to
bounds. Greedy repeatedly exchanges the lowest-value allocated quantum for the highest-value
feasible unallocated quantum; a positive-gain exchange strictly increases utility, and termination
(no positive-gain exchange) is exactly the exchange-optimality condition for separable concave
discrete allocation. Hence the quantized solution is optimal; continuous-optimum error is bounded by
the value of at most one quantum at each boundary.

### 5. Executor Safety Invariants and Release Ledger

Per round, keep a ledger with three byte counters per donor:

- `planned_release[d]` — bytes the solver intends to take from `d`.
- `acknowledged_release[d]` — bytes actually released by `d`, confirmed by actual-budget observation.
- `spent_release[d]` — released bytes already assigned to receiver grows.

**Accounting rule (invariant, at all times):**
`0 <= spent_release[d] <= acknowledged_release[d] <= planned_release[d]`.

A receiver grow consumes bytes only by debiting donor ledgers: for grow `g`,
`grow_bytes[g] = sum_d debit[d, g]`, and for every donor `sum_g debit[d, g] = spent_release[d] <=
acknowledged_release[d]`. No byte appears in two receiver grows — **the no-double-claimed-slack
invariant.**

**Release-before-grow:** the executor issues donor shrinks before any receiver grow consuming those
bytes; a donor's bytes become spendable only after `_wait_for_release(donor, target)` confirms
actual capacity `<= target` within tolerance; receiver grow is prohibited while
`has_pending_capacity_release()` is true; a multi-donor-funded receiver grows by at most the sum of
acknowledged, unspent donor releases; a donor funding multiple receivers debits disjoint byte ranges.

**Conservation at every step:** with `desired_b_i(t)` the desired budget at step `t`,
`sum_i desired_b_i(t) + unspent_acknowledged_release(t) = B_elastic`, and never
`sum_i actual_b_i(t) > B_elastic + tolerance`. Temporary **under**-allocation (donor released, not
yet reassigned) is allowed; temporary **over**-allocation is not.

### 6. Failure Handling and Rollback

- **Donor shrink fails before convergence:** mark failed; grow no receiver from that donor; drop its
  planned transfers; put the donor on failed-donor cooldown (as with current V1 `shrink_timeout` /
  `actual_budget_not_released` / `pending_shrink` / `pending_shrink_before_expand`).
- **Shrink returns but release not acknowledged:** treat `acknowledged_release[d] = 0`; abort every
  grow funded by `d`; attempt donor rollback to previous desired budget; if rollback fails/times
  out, remain conservatively under-allocated and keep `d` on cooldown — never compensate by growing
  another receiver with unacknowledged bytes.
- **Mixed multi-donor round:** execute only the subplan funded by acknowledged releases; recompute
  each grow from the ledger; suppress grows below the minimum effective adjustment; preserve bounds
  and conservation after truncation; report partial success only for bytes both released and grown.
- **Receiver grow fails after acknowledged releases:** roll back the receiver and the funding
  donors; if donor rollback cannot converge, leave those bytes unspent/under-allocated; never
  redirect them to another receiver until a fresh evaluation round observes the state.

**Safe-degradation rule:** a failed round may reduce progress but must never violate conservation,
bounds, release-before-grow, or no-double-claim. The worst acceptable outcome is conservative
under-allocation plus donor cooldown; over-allocation is never acceptable.

### 7. N=2 Consistency Check

With `N = 2` the generalized solver reduces to the current pairwise transfer. For components
`first`, `second`, integer quantum delta `n` gives `first' = first + n*q`, `second' = second - n*q`
with the existing bounds:

```
n_min = max(ceil((first.lower - first.budget)/q), ceil((second.budget - second.upper)/q))
n_max = min(floor((first.upper - first.budget)/q), floor((second.budget - second.lower)/q))
C_pair(n) = C_first(first + n*q) + C_second(second - n*q)
```

`_solve_transfer` picks the min-score `n in [n_min, n_max]`, accepts only if `best < base`, and
emits one paired decision (`n>0`: shrink `second`, expand `first`; `n<0`: the reverse). The
N-component greedy solver yields the same discrete minimum for separable concave objectives when
only one donor/receiver pair is feasible.

### Required Test Invariants

- **Conservation:** final elastic budgets sum to `B_elastic`; elastic + active atomic + fixed = `B`.
- **Intermediate safety:** may temporarily under-allocate after acknowledged shrink; never over-allocate.
- **Bounds:** every proposed/applied budget satisfies `min_guarantee_i <= b_i <= expand_ceiling_i`.
- **Pinned floors:** no plan shrinks below pinned/fixed non-evictable reservations.
- **Atomic handling:** active `ATOMIC_MONOLITH` components are fixed reservations (MVP), excluded from continuous transfer.
- **No double claim:** `spent_release <= acknowledged_release <= planned_release` for every donor, always.
- **Release-before-grow:** no receiver grow until the funding donor bytes are acknowledged released.
- **Monotone improvement:** accepted plans strictly decrease `sum_i C_i` (increase `J`).
- **No-regret suppression:** if no one-quantum transfer gains more than `eps`, emit no move.
- **Failure safety:** failed shrink / missing ack / pending shrink / failed grow cannot cause expansion from unacknowledged bytes.
- **Rollback safety:** rollback preserves bounds and never over-allocates.
- **N=2 compatibility:** with exactly two active elastic components the N-solver returns the same
  transfer direction and quantized optimum as the existing pairwise `_solve_transfer`.
