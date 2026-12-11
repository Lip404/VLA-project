# Research plan

Goal: a workshop-level paper (or better) and a clean public repository. A
leaderboard submission is optional and comes last.

## Framing

An analysis paper, not a new-system paper: **where does hierarchical
decomposition fail for a frozen VLA on RoboCasa365?** Results are publishable
whichever way they come out; what reviewers judge is the experimental design.

Three questions, all answerable without a trained System 2:

| | Question | Main measurement |
| --- | --- | --- |
| RQ1 | Does the frozen GR00T follow language, or mostly the image? | Counterfactual instructions on fixed scenes: which object moves |
| RQ2 | When correct atomic sub-tasks are chained, where is the loss? | Per-stage success, stage-2 start-state interventions |
| RQ3 | On unseen composites, how much can correct decomposition buy over end-to-end checkpoints? | Oracle chain (A3) vs whole instruction (A1, C1) |

RQ3's oracle number is the ceiling for any System 2. Measure it before
investing in the planner: if the ceiling is low, the bottleneck is execution
and planner work cannot help.

## Conditions

| Name | System 1 | Instruction |
| --- | --- | --- |
| A1 | atomic checkpoint | the composite's own sentence (floor) |
| A2 | atomic checkpoint | System 2 sub-tasks |
| A3 | atomic checkpoint | oracle sub-tasks, template wording (`chain`, `official`) |
| A3e | atomic checkpoint | oracle sub-tasks, composite destination (`chain`, `edited`) |
| C1 | composite / later-phase checkpoint | the composite's own sentence (strong baseline) |
| C3 | composite checkpoint | oracle sub-tasks (off its training wording; low priority) |

Stage switching in A2/A3 is oracle (simulator predicates) during the analysis.
Every run reports **strict** success (the composite env's `_check_success`) and
**relaxed** success (every stage predicate held); their gap is the cost of a
destination the atomic wording cannot express.

## Decomposable target tasks

From robocasa's own subtask labelers (`robocasa/utils/subtask_labeling`),
checked against the 65-task bank. "18" = covered by the 18-task atomic
checkpoint. "Phase" = lifelong-learning phase that trains the task end to end.

| Split | Task | 18 | Phase |
| --- | --- | --- | --- |
| seen | KettleBoiling, PreSoakPan, PrepareCoffee, RinseSinkBasin, WashLettuce | | 2 |
| seen | StackBowlsCabinet | ✓ | 2 |
| seen | DeliverStraw | ✓ | 3 |
| seen | GetToastedBread | | 3 |
| seen | SteamInMicrowave | | 4 |
| unseen | CuttingToolSelection, CategorizeCondiments | ✓ | none |
| unseen | WeighIngredients, WaffleReheat, HeatKebabSandwich, WashFruitColander | | none |

No lifelong phase contains an unseen task, so the whole lifelong line is
zero-shot on them. The most common missing skill among the other 17 targets
is a counter-to-counter pick-and-place, which is not one of the 65 atomic tasks.

## Phases

| Phase | Work | Config / script | Exit criterion |
| --- | --- | --- | --- |
| P0 infrastructure | Official budgets (per-task horizon, 16-action chunks), resumable grids, privileged-state log, upstream PrepareCoffee check, per-episode time and seed variance, reproduce baselines | `configs/experiments/p0_baseline.json`, `run_eval_grid.py` | Atomic checkpoint near the paper on 2-3 atomic tasks; C1 near the paper on DeliverStraw / StackBowlsCabinet |
| P1 System 1 choice | Fetch `lifelong_phase1`, confirm its contract from metadata, ~20 episodes on each atomic task the 15 tasks need, in target kitchens | `fetch_gr00t_checkpoint.py` | ≥ ~30% on those atomics: switch the main study to 65 tasks. Else: the multitask checkpoint in pretrain kitchens, or a 4-task case study on the 18-task checkpoint |
| P2 RQ1 | Official / paraphrased / wrong-object / absent-object / empty instructions on atomic scenes; CuttingToolSelection asks for the wrong tool | grid `instruction` with `{obj:NAME}` | Effect of wording on which object moves, with intervals |
| P3 RQ2 + RQ3 | A1 / A3 / A3e / C1 on the decomposable tasks; stage-2 interventions (arm reset, canonical drawer opening) through `run_chain(before_stage=...)` | `p3_oracle_chains_18.json`, then a 65-task version | Per-stage loss and composition gap with intervals |
| P4 System 2 v2 | Structured output (atomic task + object -> template). First a zero-shot larger VLM given the skill list; LoRA on robocasa subtask labels from pretrain composites (unseen tasks excluded) only if P3 shows headroom | — | A2 vs A3 gap |
| P5 write-up | Paper, README, reproduction scripts; optional leaderboard run with image-based switching | — | |

## Statistics

- Scenes are paired across conditions by seed; diffusion sampling makes the
  same seed flip, so run several reps per seed where affordable and summarise
  with a cluster bootstrap over scenes. Per-condition rates carry Wilson 95%
  intervals; paired condition comparisons use exact McNemar on discordant
  pairs (`summarize_eval_grid.py --pair`).
- Rough size: detecting a 20-point difference near 50% needs ~90 episodes per
  arm unpaired; large expected gaps (0% vs 40%) need ~30. Fix the numbers
  after P0 measures per-episode time and seed variance.
- Write hypotheses and the analysis plan down before P3 runs.

## Threats to validity to report

- Measurements before 2026-12-11 used a flat 750-step budget and 5-action
  replanning; they are not comparable with the paper and are not reused.
- Kitchen split: the lifelong and multitask checkpoints train in pretrain
  kitchens; target_posttraining checkpoints in target kitchens. Evaluate all
  checkpoints on the same split, and report both where possible.
- Unverified checkpoints (everything but `atomic_seen`) must have their
  embodiment and data config confirmed from metadata before use.
- System 2 v1 was trained on one atomic task (PickPlaceCounterToCabinet,
  target kitchens) with labels written by the same 2B model, and its v1
  validation split leaked episodes. It is a baseline only.

## Not now

- Training a new LoRA before P3.
- Switching to GR00T N1.6 / N1.7: RoboCasa365's released checkpoints are all
  N1.5, and the composite / lifelong baselines would lose comparability.
- Chasing the leaderboard. Its agentic track forbids privileged state and
  in-episode success signals, so oracle switching would have to be replaced
  by image-based progress detection; ask robocasa@googlegroups.com whether a
  planner trained on robocasa subtask labels is allowed before relying on it.
