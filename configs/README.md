# Scenario configuration

MOSAIC does **not** load scenario configuration from files in this directory.
Scenario configuration is defined in code, as validated `ScenarioConfig`
dataclass instances, in the research package:

- Type: `ScenarioConfig` in `environment/research/types.py`
  (also importable as `mosaic.types.ScenarioConfig` when the research core is
  installed under the `mosaic` package name).
- Registry: `SCENARIOS` in `environment/research/benchmark.py`
  (also importable as `mosaic.benchmark.SCENARIOS`), mapping each scenario
  name to its frozen `ScenarioConfig`. Evaluation splits are defined
  alongside it as `SPLIT_SEEDS`
  (`train`/`val`/`id_test`/`ood_test`/`stress`).

Nothing in this repository reads YAML (or JSON/TOML) scenario files at
runtime. To change a scenario, edit the `ScenarioConfig` construction in the
registry (or derive a variant in code with `dataclasses.replace`, as several
experiment scripts do) — do not add a config file and expect the benchmark
to pick it up. The YAML block at the bottom of this document is a
documentation rendering of one registry entry only.

## ScenarioConfig fields

`ScenarioConfig` (defaults in parentheses):

| Field | Meaning |
|---|---|
| `name` (required) | Scenario name, e.g. `B2_heterogeneous` |
| `family` (required) | Family id, `B1` to `B5` |
| `horizon` (`50`) | Episode length in steps |
| `obs_mode` (`"partial"`) | Observation regime: `oracle` \| `partial` \| `noisy` |
| `noise` (`0.05`) | Observation noise scale |
| `missing_rate` (`0.15`) | Fraction of missing observations |
| `delay` (`1`) | Observation delay in steps |
| `drift_rate` (`0.0`) | Gradual preference drift per step |
| `abrupt_at` (`-1`) | Step of the abrupt preference shift; `-1` disables it |
| `pop_shift` (`0.0`) | Out-of-distribution shift magnitude on the user population distribution |
| `unavailable_frac` (`0.15`) | Fraction of the content catalogue masked as unavailable |
| `term_scale` (`1.0`) | Termination-hazard multiplier; `< 1` gives longer sessions |
| `seed` (`0`) | Scenario seed |

The registry entry's `hash()` method gives a short content hash of the
configuration, used to version scenarios.

## The five scenario families (B1-B5)

The registry defines one scenario per family:

| Scenario | Configuration deltas vs defaults | Purpose |
|---|---|---|
| `B1_stationary` | `obs_mode="oracle"` | Stationary environment with fully observed (oracle) latent state. Sanity and ceiling regime: checks whether well-being-constrained control works when there is no estimation problem at all. |
| `B2_heterogeneous` | `obs_mode="partial"` (all else default) | Heterogeneous user population under partial observability. The core in-distribution benchmark: the agent must infer differing user parameters from behaviour instead of observing them. |
| `B3_drift` | B2 plus `drift_rate=0.01`, `abrupt_at=25` | Temporal preference drift, both gradual (per-step drift) and abrupt (a preference roll at step 25). Tests adaptation to non-stationary users within an episode. |
| `B4_partial` | `obs_mode="noisy"`, `noise=0.08`, `missing_rate=0.25` | Partial observability with noisy, frequently missing feedback. Tests robustness of belief tracking and constrained control when observations degrade. |
| `B5_shift` | B4 plus `pop_shift=1.0` | Distribution shift and adversarial stress: the user population distribution shifts out of distribution (applied on the `ood_test`/`stress` splits). Tests generalisation of a frozen policy beyond its training population. |

Scientific framing per family (from the project plan): B1 stationary
environment; B2 heterogeneous user population; B3 temporal preference drift
including gradual and abrupt changes; B4 partial observability and noisy
feedback; B5 distribution shift and adversarial stress.

## Example: B2 rendered as YAML (documentation only)

The block below is a human-readable rendering of the registry entry
`SCENARIOS["B2_heterogeneous"]` =
`ScenarioConfig("B2_heterogeneous", "B2", obs_mode="partial")` with all
remaining fields at their dataclass defaults. It is **not** loaded by any
code; it exists so the configuration can be read, diffed, and cited without
opening the source.

```yaml
# Documentation rendering of SCENARIOS["B2_heterogeneous"] — not parsed at runtime.
name: B2_heterogeneous
family: B2
horizon: 50
obs_mode: partial        # latent user state is hidden; the agent sees partial observations
noise: 0.05              # dataclass default
missing_rate: 0.15       # dataclass default
delay: 1
drift_rate: 0.0          # stationary preferences (contrast B3)
abrupt_at: -1            # no abrupt shift (contrast B3, which uses 25)
pop_shift: 0.0           # in-distribution population (contrast B5, which uses 1.0)
unavailable_frac: 0.15   # 15% of the catalogue is masked as unavailable
term_scale: 1.0          # default termination hazard
seed: 0
```
