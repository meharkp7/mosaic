# MOSAIC — IPW Estimator & Material-Induced-Regime Report

Two named next steps were attempted. Both produced negative or confounded
results, reported as such. Seed namespace 11000, frozen comparators intact.

## Regime 1 — epsilon-greedy logging (known propensities, eps=0.3)
Intrinsic error: tracking 0.544 · IPW 0.552 · IPW+debiased 0.554. IPW does
not correct the estimator's exposure bias here. Two reasons, one a design
confound I am disclosing rather than hiding: the IPW update renormalises by
0.3, so the IPW variants also have a *smaller effective learning rate* —
the comparison is not propensity-only. Second, with only ~15 steps and
clicks as the signal, inverse-propensity weights (up to 10x on exploration
items) mostly amplify noise from items the user did not care about.
Exploration logging also made absolute identification worse for everyone
(0.54 vs 0.42 under greedy logging): irrelevant exposure is not free data.

## Regime 2 — repeater driver (intended: material induced shift)
**The material-induced regime could not be created.** Recommending the same
manipulative, habit-forming item every step yields a true induced shift of
only 0.003. Structural reason, verified in the dynamics: preference
reinforcement fires only on *genuine* clicks (genuine interest > 0.3) toward
items the user already finds relevant, and episodes end within ~15 steps.
Under those rules no policy in natural episodes can drag preferences far —
the induced channel is self-limiting by construction in this simulator.
(One cell, ipw_debiased at 0.397 vs tracking 0.419, is attributable to the
0.3 learning-rate confound above, not to propensity correction at p=1.)

## Conclusion
In MOSAIC as built, intrinsic-preference recovery is bounded by ordinary
identification error (~0.42), the induced component is structurally small
(<=0.006 in every natural regime tried), IPW on consumed-item updates does
not beat naive tracking, and the only reliable intrinsic estimator remains
the experimental factorial (pause vs recommend, matched users). If induced
preference change is to be a first-class research object, the *simulator*
needs a regime where it can be material — e.g. longer sessions with
habit-gated reinforcement — and changing simulator dynamics to manufacture
that effect would be a modelling decision requiring its own justification,
not an estimator fix. I recommend stopping the intrinsic-preference line
here and treating "induced change is small and design-identifiable only"
as the settled MOSAIC finding on this question.
Artefacts: experiments/ipw/summary.json; 101 tests passing.
