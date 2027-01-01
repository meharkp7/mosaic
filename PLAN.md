# MOSAIC — MASTER RESEARCH ARCHITECTURE AND TECHNICAL SYSTEM DESIGN

## ROLE AND EXPECTATIONS

Act as a principal research scientist, reinforcement learning researcher, mathematical modeller, simulation architect and senior research software engineer.

You are responsible for designing the complete technical architecture of MOSAIC.

This is not a conventional software development assignment. You are designing a research-grade reinforcement learning environment, behavioural simulation framework, constrained policy-learning methodology and reproducible benchmark.

Your architecture must be sufficiently detailed that an independent engineering team could implement the entire system without having to make fundamental architectural or mathematical decisions themselves.

Do not produce a superficial overview, generic feature list, or a collection of loosely connected modules.

I expect a rigorous technical specification containing:
- System architecture.
- Mathematical formulation.
- Component-level architecture.
- Behavioural and stochastic modelling.
- Data structures and interfaces.
- RL algorithm architecture.
- Benchmark and evaluation methodology.
- Repository structure.
- Inter-component data flow.
- Testing and validation requirements.
- Implementation sequence and acceptance criteria.

You must reason about the interactions between all components rather than designing each subsystem independently.

---

# PART 1 — PROJECT DEFINITION

## 1.1 Project identity

Project name:

MOSAIC

Full form:

Modelling of Sequential Adaptive Interaction and Control.

Research title:

MOSAIC: A Behaviourally Adaptive Benchmark for Well-Being-Constrained Reinforcement Learning in Recommendation Systems.

## 1.2 Central research problem

MOSAIC investigates the following question:

Can a recommendation policy sustain meaningful user engagement while respecting long-term user wellbeing constraints under heterogeneous populations, partial observability, temporal preference drift and distribution shift?

The system must study the tension between:
- Short-term engagement.
- Genuine user interest.
- Long-term satisfaction.
- Trust preservation.
- Content diversity.
- User autonomy.
- Cognitive fatigue.
- Manipulative exposure.
- Harmful habit formation.

The project is primarily a research benchmark and RL experimentation platform, not a commercial recommendation product.

## 1.3 Research priorities

Three components must receive the greatest engineering and scientific attention:

1. Behaviourally realistic and mathematically defensible simulation environment.
2. Rigorous PPO-based constrained and risk-sensitive policy methodology.
3. Reproducible benchmark and evaluation framework.

The frontend, API and visualizations are secondary and must not drive the architecture.

## 1.4 Existing repository

The existing project originated as Equilibria.

Before proposing a migration:
- Inspect the complete existing repository.
- Understand the current implementation.
- Identify reusable modules.
- Identify incorrect or inconsistent implementations.
- Identify missing research capabilities.
- Map existing modules to the proposed MOSAIC architecture.

Do not assume that a feature exists merely because a similarly named file exists.

Do not modify any files during this task.

---

# PART 2 — SYSTEM-LEVEL ARCHITECTURE

Design the complete system around six stages.

These stages must form one integrated sequential decision-making and learning system, not six disconnected modules.

The architecture must include:

1. Benchmark and Scenario Specification.
2. Population and Behavioural Generation.
3. Environment and Observation Construction.
4. Policy and Decision Engine.
5. Behavioural Transition and Feedback Engine.
6. Training, Benchmarking and Scientific Evaluation.

The system must preserve the following architectural invariant:

The environment, simulation, objective specification and evaluation framework must remain independent of the particular RL algorithm.

Changing PPO to another compatible policy must not require rebuilding the behavioural simulator.

Similarly, the benchmark grader must remain independent of the training reward.

## 2.1 Required architecture diagram

Produce a detailed system architecture diagram.

It must explicitly show:

- All six stages.
- Every major subsystem inside each stage.
- Inputs and outputs of each subsystem.
- Data passed between stages.
- Control flow.
- Policy-learning feedback loop.
- State-transition feedback loop.
- Evaluation trajectory logging.
- Configuration and seed propagation.
- Checkpoint and experiment artefact flow.
- Frontend and API boundary.

The diagram must show that Stages 04 and 05 interact at every timestep.

Stage 06 must support both:
- Policy training and policy updates.
- Independent evaluation of frozen policies.

Stage 06 must not be represented as merely the last step of a linear pipeline.

Provide:
1. Overall architecture diagram.
2. Detailed interaction-loop diagram.
3. Component dependency diagram.
4. Experiment lifecycle diagram.

Use Mermaid diagrams with clear labels.

For each diagram, explain the flow in detail.

---

# PART 3 — STAGE-BY-STAGE TECHNICAL SPECIFICATION

For EVERY stage, provide the following:

1. Purpose.
2. Research responsibility.
3. Inputs.
4. Internal components.
5. Mathematical formulation, wherever applicable.
6. Algorithms and implementation methods.
7. Internal data structures.
8. Input/output interfaces.
9. Outputs.
10. Dependencies on other stages.
11. Failure cases and edge cases.
12. Unit and integration tests.
13. Acceptance criteria.
14. Explicit decisions that must be frozen before implementation.

Do not skip any of these categories.

## STAGE 01 — BENCHMARK AND SCENARIO SPECIFICATION

### Objective

Define the experimental world independently of the policy.

This stage determines what conditions the RL policy encounters and what hypotheses the benchmark evaluates.

### Required subsystems

A. Scenario Registry

Design a registry that stores versioned benchmark scenarios.

Define:
- Scenario identifiers.
- Scenario families.
- Configuration schema.
- Parameter validation.
- Scenario versioning.
- Scenario hashing.
- Reproducibility metadata.

B. Population Configuration

Define distributions for:
- User preferences.
- Behavioural sensitivities.
- Fatigue susceptibility.
- Recovery rates.
- Trust dynamics.
- Manipulation susceptibility.
- Habit sensitivity.
- Session termination propensity.

C. Content Configuration

Define distributions and constraints for content attributes.

D. Objective Specification

Define the reward dimensions and their interpretation.

E. Constraint Specification

Define the constraint costs, thresholds and units.

F. Data Split Manager

Define:
- Training split.
- Validation split.
- In-distribution test split.
- Out-of-distribution test split.
- Stress-test split.

Explain how user-instance leakage, scenario leakage and seed leakage will be prevented.

G. Seed Manifest

Define independent random-number streams for:
- Population generation.
- Content generation.
- User response.
- State transitions.
- Policy exploration.
- Evaluation.

### Benchmark families

Define these five scenario families in detail:

B1. Stationary environment.

B2. Heterogeneous user population.

B3. Temporal preference drift, including gradual and abrupt changes.

B4. Partial observability and noisy feedback.

B5. Distribution shift and adversarial stress.

For each family specify:
- Scientific question.
- Parameters that change.
- Parameters held fixed.
- Expected behavioural effects.
- Training and evaluation conditions.
- Relevant metrics.
- Possible failure modes.

Do not arbitrarily invent dozens of scenarios. Begin with a carefully defined benchmark family and a controlled number of configurations.

### Output

An immutable, versioned scenario specification that can reproduce an experiment using its configuration and seed manifest.

---

## STAGE 02 — POPULATION AND BEHAVIOURAL GENERATION

### Objective

Generate a heterogeneous synthetic population whose members exhibit distinct preferences, behavioural sensitivities and temporal responses.

This stage is central to the validity of the research.

Do not model users as a handful of deterministic personas.

Use continuous, parameterized distributions. Interpretable archetypes may exist as analytical slices, but must not be the only representation of the population.

### A. User parameter model

Define a formal user parameter vector:

θᵤ.

It should account for:
- Topic affinity.
- Novelty preference.
- Diversity preference.
- Genuine interest sensitivity.
- Content quality sensitivity.
- Engagement sensitivity.
- Fatigue sensitivity.
- Recovery rate.
- Trust gain and loss rates.
- Manipulation susceptibility.
- Habit sensitivity.
- Termination propensity.

For every parameter define:
- Mathematical symbol.
- Meaning.
- Valid range.
- Distribution.
- Whether it is static or dynamic.
- Whether it is observable to the agent.
- Whether it is available only to the simulator.
- Dependencies and correlations with other parameters.

Specify the population distribution:

θᵤ ~ Pφ(θ).

Explain how Pφ is constructed and sampled.

Do not assume all parameters are independent. Introduce correlations only where scientifically justified.

### B. User preference model

Define:
- Initial preference distribution.
- Topic affinity representation.
- Preference normalization.
- Preference evolution.
- Gradual preference drift.
- Abrupt preference shift.
- Interest decay.
- Novelty effects.
- Preference recovery.

Provide mathematical transition equations and explain their parameters.

### C. Content generator

Represent each content item using a formally defined feature vector.

At minimum:

xᵢ = (rᵢ, eᵢ, nᵢ, mᵢ, aᵢ, qᵢ)

Where:
- r: Relevance.
- e: Educational value.
- n: Novelty.
- m: Manipulation intensity.
- a: Habit-forming characteristics.
- q: Content quality.

Explain how content is generated, how feature distributions are sampled, and how feature correlations are controlled.

Manipulation and habit-forming characteristics must be treated as distinct variables.

Do not assume addictiveness is equivalent to engagement.

### D. Behavioural response model

Define how a user responds to recommended content.

Separate:
- Genuine interest.
- Raw interaction or click propensity.
- Habitual engagement.
- Compulsive or repetitive engagement proxies.
- Satisfaction.
- Skip or rejection behaviour.

Specify the probabilistic response model.

Explain how user-specific parameters affect response probabilities.

Do not use a manually hardcoded relationship between addictiveness and engagement as the primary behavioural model.

### E. Population sampling

Define how the system creates:
- Individual users.
- User cohorts.
- Held-out populations.
- Extreme or stress-test populations.

### Output

A generated population, content catalogue, user parameter records and ground-truth latent information.

Ground-truth user parameters must remain hidden from the policy when the selected observation regime does not permit access to them.

---

## STAGE 03 — ENVIRONMENT AND OBSERVATION CONSTRUCTION

### Objective

Implement the formal sequential decision-making environment.

Use a Gymnasium-compatible interface.

Formulate the problem as a POMDP:

E = (S, A, O, T, Z, R, C, γ).

Define every element precisely.

### A. Latent state

Define the full state vector:

sₜ = (pₜ, bₜ, wₜ, hₜ, cₜ).

Where the components represent:
- User preferences.
- Behavioural state.
- Wellbeing state.
- Interaction history.
- Context.

Expand every component into exact variables.

For every variable specify:
- Meaning.
- Range.
- Data type.
- Initial distribution.
- Transition function.
- Whether it is latent or observable.
- Whether it is logged for analysis.

Avoid undefined or duplicated state variables.

### B. Observation model

Define:

oₜ ~ Z(oₜ | sₜ, aₜ₋₁).

Implement three mandatory regimes:

1. Oracle observation.
2. Partial observation.
3. Noisy and delayed partial observation.

For each regime explain:
- Which variables are visible.
- Which variables are hidden.
- Which signals are available.
- Noise distribution.
- Missingness mechanism.
- Feedback delay.
- Observation construction.
- Implications for policy learning.

Do not expose latent simulator state to the policy through debugging information.

### C. Action space

Define the complete action space:

- recommend(item).
- diversify.
- explore_topic.
- pause.

Explain how each action works mathematically and operationally.

Define:
- Action encoding.
- Valid action conditions.
- Action masks.
- Content availability.
- Invalid action handling.
- Action logging.

Invalid actions must never be silently converted into a different action and rewarded as if the requested action occurred.

The same masking semantics must apply during training, validation and inference.

### D. Transition and termination interface

Define the interface between the environment and Stage 05.

Specify:
- State initialization.
- Observation generation.
- Action execution.
- Transition invocation.
- Reward and cost retrieval.
- Episode termination.
- Truncation.
- Diagnostic information.

Define stochastic session termination based on defensible user and context dynamics, alongside maximum episode horizon.

### E. Gymnasium interface

Specify the exact expected reset() and step() signatures, return values and information fields.

Explain how latent state is exposed for logging without leaking into policy observations.

### Output

A reproducible Gymnasium-compatible POMDP environment.

---

## STAGE 04 — POLICY AND DECISION ENGINE

### Objective

Implement the algorithms that learn recommendation policies under long-term objectives and behavioural constraints.

This stage is the principal algorithmic research component.

### A. Policy architecture

Define the complete neural architecture.

Specify:
- Input encoder.
- Feature normalization.
- Actor network.
- Engagement critic.
- Individual cost critics.
- Action masking.
- Policy distribution.
- Action selection.
- Recurrent state handling.

Define dimensions, tensor shapes and interfaces wherever possible.

### B. Mandatory baselines

Implement and formally define:

1. Random policy.
2. Greedy relevance policy.
3. Greedy engagement policy.
4. Heuristic policy.
5. Standard PPO.
6. Maskable PPO.
7. Recurrent PPO.

Explain the purpose of every baseline and the specific hypothesis it tests.

Greedy engagement is mandatory. The RL method must demonstrate measurable value over a non-RL strategy.

### C. Constrained policy optimization

Define the base optimization problem:

maxπ J_E(π)

subject to:

J_Cj(π) ≤ d_j.

Define:
- Engagement return.
- Individual cost returns.
- Discounting.
- Episode-level aggregation.
- Constraint thresholds.
- Feasibility.

### D. Multi-cost critics

Define separate critics for each cost dimension.

For example:

V_C = [V_F, V_T, V_M, V_H].

Explain:
- What each critic estimates.
- Its target.
- Its loss.
- Its update schedule.
- How it interacts with the actor.
- How cost advantages are calculated.

Do not collapse separate cost dimensions into one penalty without a formal justification.

### E. Lagrangian optimization

Specify:

L(θ, λ) = J_E(πθ) − Σⱼ λⱼ(J_Cj(πθ) − dⱼ).

Define the multiplier update:

λⱼ ← [λⱼ + ηλ(Ĵ_Cj − dⱼ)]₊.

Explain:
- Multiplier initialization.
- Learning rate.
- Projection.
- Stability.
- Oscillation.
- Convergence diagnostics.
- Constraint feasibility monitoring.

### F. CVaR risk sensitivity

Investigate:

CVaRα(Cⱼ) ≤ dⱼ.

Define precisely:
- The random cost variable.
- Tail probability.
- Confidence level.
- Episode-level or trajectory-level risk.
- Estimator.
- Optimization method.
- Sampling requirements.
- Variance and stability considerations.

Explain how CVaR optimization differs from mean-cost constraints.

### G. Proposed research algorithm

Investigate a behaviourally adaptive, uncertainty-sensitive constrained PPO method.

The potential mechanism is:

When the policy has greater uncertainty about the user's latent behavioural or wellbeing state, its effective constraint budget becomes more conservative.

Do not assume this mechanism is novel.

First:
1. Define uncertainty mathematically.
2. Specify whether it comes from a belief distribution, predictive uncertainty or another defensible estimator.
3. Define how uncertainty changes the constraint budget.
4. Define the effective budget function.
5. Prove or justify its properties.
6. Explain how it interacts with Lagrangian multipliers.
7. Explain how it interacts with CVaR.
8. Identify possible degenerate behaviour.
9. Design ablations that isolate its contribution.

Compare at least these approaches:
- Standard PPO.
- Lagrangian PPO.
- CVaR-constrained PPO.
- Uncertainty-adaptive constrained PPO.

Do not combine GRU, Bayesian filtering, CVaR and adaptive constraints automatically.

Treat alternative state-estimation approaches as competing methods and justify each experiment.

### H. Algorithm specification

Provide:
- Mathematical objective.
- Pseudocode.
- Data collection process.
- Rollout buffer structure.
- Advantage estimation.
- Actor update.
- Critic updates.
- Multiplier updates.
- Checkpointing.
- Training diagnostics.
- Numerical stability precautions.

### Output

An algorithmically specified and testable policy-learning framework.

---

## STAGE 05 — BEHAVIOURAL TRANSITION AND FEEDBACK ENGINE

### Objective

Simulate the consequences of every action and produce the updated latent state, reward vector and constraint-cost vector.

This stage must remain independent of the policy implementation.

### A. Transition architecture

Define:

sₜ₊₁ ~ T(sₜ₊₁ | sₜ, aₜ).

Use modular, independently testable transition functions.

At minimum implement:

1. Engagement response.
2. Satisfaction transition.
3. Fatigue transition.
4. Trust transition.
5. Habit evolution.
6. Preference evolution.
7. Diversity tracking.
8. Autonomy dynamics.
9. Session termination.

### B. Mathematical dynamics

Specify a complete equation for every state variable.

For example, fatigue may follow:

Fₜ₊₁ = clip(Fₜ + αᵤ I_load − βᵤ I_recovery + εₜ, 0, 1).

But do not stop at this example.

Define:
- Interaction load.
- Recovery input.
- User-dependent parameters.
- Noise.
- Bounds.
- Initial conditions.
- Boundary behaviour.

Trust dynamics should account for asymmetric losses and gains if supported by the modelling assumptions.

Preference drift must be distinguishable from random measurement noise.

Habit evolution must be separately modelled from manipulation exposure.

Every equation must include an explanation of every symbol.

### C. Reward vector

Keep reward and costs separate.

Define:

Rₜ = [Eₜ, Sₜ, Tₜ, Dₜ, Aₜ].

Where:
- E: Genuine engagement.
- S: Satisfaction.
- T: Trust.
- D: Diversity.
- A: Autonomy.

For each component specify:
- Formula.
- Range.
- Units or interpretation.
- Normalization.
- Aggregation.
- Whether it is optimized directly or used for reporting.

### D. Constraint-cost vector

Define:

Cₜ = [Fₜ, Mₜ, Hₜ, Lₜ].

Where:
- F: Fatigue burden.
- M: Manipulation exposure.
- H: Harmful habit-formation proxy.
- L: Trust degradation.

For each cost specify:
- Mathematical formula.
- Valid range.
- Threshold.
- Aggregation.
- Time horizon.
- Whether the cost is instantaneous or cumulative.

Do not use one weighted scalar as both the training reward and independent grader.

### E. Transition validation

Design controlled intervention experiments.

Examples:
- Repeated high-load content should produce predictable fatigue changes.
- Recovery actions should reduce fatigue according to user-specific recovery rates.
- Repeated low-quality or manipulative recommendations should affect trust according to the specified dynamics.
- Preference shifts should change the response to content.
- Different user sensitivities should produce different trajectories under identical actions.

These are model-validation tests, not assumptions about real-world clinical effects.

### Output

Updated state, reward vector, cost vector and a complete trajectory record.

---

## STAGE 06 — TRAINING, BENCHMARKING AND SCIENTIFIC EVALUATION

### Objective

Determine whether the learned policy actually improves long-term outcomes and generalizes under difficult conditions.

Evaluation must remain independent of the scalar training reward.

### A. Experiment runner

Define:
- Experiment configuration.
- Policy selection.
- Scenario selection.
- Seed selection.
- Training parameters.
- Validation.
- Checkpoint selection.
- Evaluation.
- Result serialization.

### B. Evaluation metrics

Specify precise formulas and aggregation methods for:

Engagement:
- Raw engagement.
- Genuine engagement.
- Long-term engagement.

Wellbeing:
- Satisfaction.
- Fatigue burden.
- Trust trajectory.
- Manipulation exposure.
- Habit-related cost.
- Autonomy.

Robustness:
- OOD performance.
- Worst-group performance.
- Constraint violation rates.
- CVaR.
- Distributional performance.

Policy quality:
- Content diversity.
- Pareto frontier.
- Pareto hypervolume.
- Engagement-wellbeing trade-offs.

Do not report a single aggregate score as the only benchmark result.

### C. Statistical validation

Implement:
- At least five independent seeds for initial comparisons, with power or precision analysis determining whether more are needed.
- Paired scenario evaluation.
- Bootstrap confidence intervals.
- Effect sizes.
- Appropriate paired statistical tests.
- Multiple-comparison correction.
- Sensitivity analysis.
- Ablations.

Explain when each method is appropriate and what assumptions it requires.

### D. Reward-hacking evaluation

Include mandatory adversarial probes:

1. Pause-spam to avoid accumulating costs.
2. Repetitive engagement farming.
3. Sacrificing a user subgroup to improve aggregate metrics.
4. Gaming final trust while producing poor intermediate trajectories.
5. Exploiting termination rules.
6. Exploiting missing or delayed observations.
7. Exploiting normalization or constraint thresholds.

For every probe define:
- Attack scenario.
- Expected failure.
- Detection metric.
- Acceptance criterion.

### E. Experiment artefacts

Define a complete experiment directory:

experiment_id/
- config.yaml
- env_version.json
- seed_manifest.json
- checkpoint/
- training_metrics.csv
- evaluation_metrics.csv
- trajectories.parquet
- violations.csv
- stats.json
- summary.md

Specify the schema and meaning of each artefact.

### F. Reproduction

Design a one-command experiment reproduction workflow.

A fresh repository clone should be able to recreate a reported experiment using its configuration, version and seed manifest.

### Output

A scientifically defensible benchmark report with reproducible evidence.

---

# PART 4 — COMPLETE DATA ARCHITECTURE

Define the internal data model across all stages.

Do not merely list Python filenames.

Specify the actual objects and schemas.

At minimum define:

1. UserProfile.
2. UserParameters.
3. UserLatentState.
4. ContentItem.
5. ContentCatalogue.
6. ScenarioConfig.
7. EnvironmentState.
8. Observation.
9. Action.
10. ActionMask.
11. RewardVector.
12. CostVector.
13. TransitionRecord.
14. EpisodeTrajectory.
15. ExperimentConfig.
16. EvaluationResult.
17. PolicyCheckpoint.
18. SeedManifest.

For every object include:
- Fields.
- Types.
- Valid ranges.
- Optional fields.
- Validation rules.
- Which stage owns it.
- Which stages consume it.

Specify serialization formats and storage strategy.

Prefer typed Python structures and validated configuration schemas.

Use Parquet for large trajectory datasets where appropriate.

---

# PART 5 — INTER-STAGE CONTRACTS AND DATA FLOW

Define explicit contracts between stages.

For every connection specify:

- Producer.
- Consumer.
- Data schema.
- Required fields.
- Optional fields.
- Validation rules.
- Error handling.
- Version compatibility.

Pay particular attention to:

Stage 01 → Stage 02:
Scenario configuration and population distributions.

Stage 02 → Stage 03:
Generated population, content catalogue and latent user parameters.

Stage 03 → Stage 04:
Observations and valid-action masks.

Stage 04 → Stage 05:
Selected action and action metadata.

Stage 05 → Stage 03:
Updated state and next observation.

Stage 05 → Stage 04/06:
Reward and cost signals.

Stage 04 → Stage 06:
Policy checkpoints and training metadata.

Stage 06 → Stage 04:
Updated policy parameters and constraint multipliers during training.

Stage 05 → Stage 06:
Trajectory logs and behavioural outcomes.

Stage 06 → Final outputs:
Evaluation reports, statistical results and reproducibility artefacts.

Make the distinction between training-time data and evaluation-only data explicit.

---

# PART 6 — COMPLETE TARGET REPOSITORY ARCHITECTURE

Produce the final directory structure.

Use this as an initial architectural direction, but improve it wherever necessary:

MOSAIC/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
│
├── configs/
│   ├── environment/
│   ├── populations/
│   ├── content/
│   ├── scenarios/
│   ├── objectives/
│   ├── constraints/
│   └── algorithms/
│
├── mosaic/
│   ├── environment/
│   │   ├── core.py
│   │   ├── state.py
│   │   ├── actions.py
│   │   ├── observations.py
│   │   ├── transitions.py
│   │   └── termination.py
│   │
│   ├── simulation/
│   │   ├── population.py
│   │   ├── user_generator.py
│   │   ├── content_generator.py
│   │   ├── response_model.py
│   │   ├── preference_dynamics.py
│   │   ├── wellbeing_dynamics.py
│   │   └── behavioural_dynamics.py
│   │
│   ├── objectives/
│   │   ├── reward_vector.py
│   │   ├── cost_functions.py
│   │   ├── constraints.py
│   │   └── evaluation_metrics.py
│   │
│   ├── algorithms/
│   │   ├── baselines/
│   │   ├── ppo/
│   │   ├── constrained_ppo/
│   │   ├── recurrent_ppo/
│   │   └── buffers/
│   │
│   ├── benchmark/
│   │   ├── registry.py
│   │   ├── distributions.py
│   │   ├── scenarios/
│   │   ├── splits.py
│   │   ├── evaluation.py
│   │   ├── robustness.py
│   │   └── statistics.py
│   │
│   ├── experiments/
│   │   ├── runner.py
│   │   ├── tracking.py
│   │   ├── checkpoints.py
│   │   └── reporting.py
│   │
│   └── utils/
│       ├── seeding.py
│       ├── validation.py
│       └── serialization.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── run_benchmark.py
│   └── reproduce.py
│
├── tests/
│   ├── environment/
│   ├── simulation/
│   ├── objectives/
│   ├── algorithms/
│   ├── benchmark/
│   └── reproducibility/
│
├── experiments/
│   ├── configs/
│   ├── ablations/
│   └── results/
│
├── docs/
│   ├── architecture.md
│   ├── mathematical_formulation.md
│   ├── environment_specification.md
│   ├── algorithm_specification.md
│   ├── benchmark_protocol.md
│   └── limitations.md
│
└── frontend/
    └── (thin, optional interface)

For every directory and major file explain:
- Responsibility.
- Contents.
- Dependencies.
- Public interfaces.
- Whether it is essential or optional.

Avoid unnecessary abstractions and excessive file fragmentation.

---

# PART 7 — API AND FRONTEND BOUNDARY

The frontend and FastAPI layer must be thin consumers of the research library.

Specify:
- API responsibilities.
- Experiment submission.
- Experiment status.
- Checkpoint retrieval.
- Trajectory inspection.
- Policy comparison.
- Evaluation report retrieval.

Do not place simulation, reward calculations, policy training or benchmark logic inside API routes or frontend components.

The entire research system must be usable through Python CLI commands without starting a web server.

Frontend features should be limited to those that materially help configure experiments, inspect trajectories and compare policies.

Do not build multiple dashboards or unnecessary product functionality.

---

# PART 8 — RESEARCH NOVELTY AND LITERATURE POSITIONING

Do not assume the proposed method is novel simply because several established techniques are combined.

Investigate these potential contributions:

C1. Behaviourally heterogeneous and temporally adaptive benchmark.

C2. Behaviourally adaptive, risk-sensitive constrained PPO.

C3. Population-level and individual-level robustness evaluation.

C4. Observability versus wellbeing trade-off.

For every contribution define:

- Exact research claim.
- Existing related methods.
- What is genuinely different.
- Mathematical contribution.
- Required experiments.
- Baselines.
- Ablations.
- Evidence required to support the claim.
- Conditions under which the claim must be rejected.

Explicitly compare the proposed methodology with:
- Standard constrained RL.
- Lagrangian policy optimization.
- CVaR-constrained policy optimization.
- Multi-objective recommendation.
- Long-term interactive recommendation evaluation.

Do not make a "first benchmark" or "first algorithm" claim without a thorough literature review.

If external literature is needed, use reliable primary sources and provide citations.

Clearly distinguish:
- Established methods.
- Proposed modifications.
- Unverified hypotheses.
- Genuine research contributions.

---

# PART 9 — TESTING AND SCIENTIFIC VALIDATION

Create a comprehensive test matrix.

Include:

### Unit tests
- Every state transition.
- Every reward component.
- Every cost component.
- Every observation regime.
- Every action mask.
- Every termination rule.
- Every population sampler.

### Property tests
- State variables remain within valid bounds.
- Probabilities remain valid.
- Reward and cost dimensions remain consistent.
- Independent RNG streams behave reproducibly.
- Invalid actions cannot bypass action constraints.

### Integration tests
- Full episode execution.
- Policy-environment compatibility.
- Multi-cost rollout collection.
- Training and checkpoint saving.
- Evaluation without training-state leakage.

### Scientific validation tests
- Controlled fatigue interventions.
- Trust dynamics.
- Preference drift.
- Heterogeneous sensitivity.
- OOD generalization.
- Constraint violation behaviour.
- Reward-hacking probes.

For each test define:
- Test objective.
- Setup.
- Expected result.
- Failure interpretation.
- Acceptance criteria.

---

# PART 10 — IMPLEMENTATION ROADMAP

Design an implementation sequence based on research dependencies.

Use these milestones:

M1. Mathematical specification.

M2. Behavioural simulator.

M3. Gymnasium POMDP environment.

M4. Baseline policies and standard PPO.

M5. Constrained PPO and multi-cost critics.

M6. CVaR and proposed uncertainty-adaptive method.

M7. Benchmark and statistical evaluation.

M8. Full experimental validation and ablations.

M9. Reproducibility and release.

For every milestone provide:

- Exact deliverables.
- Files/modules involved.
- Dependencies.
- Implementation tasks.
- Unit tests.
- Integration tests.
- Expected outputs.
- Acceptance criteria.
- Exit gate.
- Common failure modes.

Do not move to a later milestone until the previous milestone's exit gate passes.

Distinguish mandatory implementation from optional research extensions.

---

# PART 11 — REQUIRED FINAL DELIVERABLES

Your response must produce the following documents, with sufficient detail to be independently implementable:

1. `system_architecture.md`
   - Complete six-stage architecture.
   - Diagrams.
   - Component responsibilities.
   - Inter-stage data flow.

2. `mathematical_formulation.md`
   - POMDP definition.
   - Complete state variables.
   - Population distributions.
   - Behavioural response model.
   - Transition equations.
   - Reward vector.
   - Cost vector.
   - Constraint formulation.
   - Termination model.

3. `environment_specification.md`
   - Gymnasium interface.
   - State and observation schemas.
   - Action space.
   - Action masking.
   - Scenario execution.

4. `algorithm_specification.md`
   - Baseline policies.
   - PPO.
   - Multi-cost critics.
   - Lagrangian updates.
   - CVaR.
   - Proposed uncertainty-adaptive method.
   - Pseudocode and training details.

5. `benchmark_protocol.md`
   - Scenario families.
   - Data splits.
   - Evaluation metrics.
   - OOD and stress testing.
   - Statistical methodology.
   - Reward-hacking probes.

6. `data_architecture.md`
   - Object schemas.
   - Data contracts.
   - Serialization.
   - Experiment artefacts.

7. `repository_architecture.md`
   - Complete directory tree.
   - File-level responsibilities.
   - Dependencies.

8. `implementation_roadmap.md`
   - Milestones.
   - Tasks.
   - Tests.
   - Exit criteria.

9. `research_positioning.md`
   - Research hypotheses.
   - Novelty claims.
   - Related work.
   - Evidence requirements.
   - Limitations.

---

# PART 12 — STRICT QUALITY REQUIREMENTS

The following rules are mandatory.

1. Do not give generic descriptions such as "implement user simulation". Define what the simulator contains and how it works.

2. Do not leave mathematical symbols undefined.

3. Do not introduce arbitrary coefficients without explaining their meaning, calibration or sensitivity analysis.

4. Do not conflate raw engagement, genuine interest, satisfaction, addiction-related proxies, manipulation and habit formation.

5. Do not assume synthetic behavioural proxies represent clinically validated human wellbeing.

6. Do not combine reward and cost dimensions prematurely.

7. Do not let the policy access hidden simulator state in partial-observation experiments.

8. Do not allow train/test leakage.

9. Do not treat CVaR or Lagrangian PPO as inherently novel.

10. Do not build the frontend before the research core.

11. Do not overengineer with distributed infrastructure, LLM user agents, multi-agent LLM orchestration or unnecessary services.

12. Do not silently invent missing scientific assumptions. Maintain an explicit assumptions register.

13. If two design alternatives are plausible, compare them, explain the trade-offs and recommend one.

14. Clearly distinguish what is mathematically established, what is a modelling assumption and what remains an experimental hypothesis.

15. All architecture decisions must have a technical or scientific justification.

16. Every major subsystem must have an independently testable interface.

17. Every stage must have explicit acceptance criteria.

18. Optimize for research validity, reproducibility, modularity and scientific defensibility rather than the number of features.

---

# EXECUTION INSTRUCTIONS

This task is an architecture and research-design assignment.

Do not implement the system yet.

First inspect the existing repository, then produce the complete architecture and all nine technical documents.

If repository access is incomplete, clearly identify what could not be inspected.

Do not modify or delete existing files.

Do not start implementation automatically after generating the documents.

At the end, provide:

1. A concise executive summary.
2. The final architecture diagram.
3. The five most consequential architectural decisions.
4. An explicit assumptions and unresolved-decisions register.
5. A list of mathematical questions that require research judgment.
6. A list of potential novelty risks.
7. A milestone-by-milestone implementation plan.
8. A final readiness assessment.

The final result must be detailed enough that we can review the complete architecture, approve it, and subsequently implement MOSAIC stage by stage without redesigning the system midway.

**Quality bar: Treat this as the technical design specification for a serious research project intended for a competitive AI/ML research publication, not as a software prototype or hackathon submission.**