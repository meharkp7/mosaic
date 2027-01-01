# MOSAIC Phase 9 — Adoption & CVaR/Adaptive Inactivity Ablation

## Adoption executed (Phase 8 recommendation)
Composite rule replaces the strict single-metric EV rule: critic_fix is now the
default for ppo/lagrangian (two retests: EV up on B1+B2, B2 engagement 0.45->0.55,
B2 final collapse 0.40->0.00), explicitly OFF for cvar/adaptive where no benefit was
shown. `PPOTrainer(critic_fix=None)` resolves by mode; an explicit bool always wins.
New parameters: `lam_lr` (default 0.01) and `cvar_tail_mult` (see below).
Frozen budgets unchanged: scale 0.6, [7.2, 1.8, 1.8, 1.2].

## Ablation design (pre-registered, experiments/phase9/preregistration.json)
Frozen 0.6 budgets, critic_fix off for both modes. One factor at a time vs baseline
(lam_lr 0.01, tail 1.75): lam_lr {0.003, 0.03} both modes; CVaR tail {1.25, 2.5}.
Screen 3 seeds on VALIDATION, primary = final-checkpoint collapse rate, then final
engagement, then best engagement. Winners confirmed at 5 seeds on test.

## Screen results (final collapse rate / final val engagement)
CVaR: baseline 1.00/0.00 (B2), 1.00/0.00 (B5); lam variants 0.33–1.00;
**tail_2.5: 0.00/0.355 (B2), 0.00/0.396 (B5)** — the only variant active everywhere.
Adaptive: no consistent winner (B2 prefers lam_lr 0.003 at 0.33 collapse, B5 prefers
0.03 at 0.67; baseline 1.00 both) — scenario-dependent, treated as unsolved.

## Confirmation at 5 seeds (test)
CVaR tail_2.5 vs baseline: final collapse B2 1.00->0.20, B5 1.00->0.00; test final
engagement 0.00->0.325 (B2), 0.00->0.342 (B5); best engagement also up (B2 id
0.292->0.354, B5 0.229->0.426). Trade-off, reported not hidden: tail costs rise
(CVaR cost max ~13 vs ~9–11) and final trust falls (B5 best trust 0.43->0.05) —
the wider tail budget buys activity by tolerating worse tail outcomes, while
reference-budget violation rates stay similar (0.11–0.17). **cvar_tail_mult default
is now 2.5** on this evidence, with the trade-off attached to it.
Adaptive lam winners confirm weakly (B2 lam 0.003: collapse 0.80->0.40, final eng
0.01->0.19; B5 lam 0.03: 1.00->0.80) — not adopted; adaptive keeps lam_lr 0.01.

## State after Phase 9
PPO/Lagrangian run critic_fix by default; CVaR runs tail 2.5 and no longer dies at
the final checkpoint; adaptive inactivity is the remaining open problem, and the
heuristic still leads on engagement. Next experiment should be a single
confirmatory benchmark (all modes with Phase 9 defaults, 5 seeds, B1–B5) rather
than more tuning — the tuning loop should now close.
