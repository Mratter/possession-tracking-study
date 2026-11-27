# Brief: how small story models learn to track who has what

Working name: to be chosen by the owner later.

## What this is

A mechanistic-interpretability study that ends in a paper draft. The owner trained TinyLM
(`E:\TinyLM`, read-only reference): a 10,573,440-parameter decoder with 8 layers, 5 heads,
width 320, rotary positions and a 256-token context, trained from scratch on TinyStories.
Its case study compares an early checkpoint with the final one and ends on an open
question: "How long can a generated story keep track of one object?"

This study takes that question seriously. It asks how a model of this size keeps track of
which character has which object, whether independently trained copies solve it the same
way, and when in training the mechanism appears.

## Questions

Fix these, or sharper versions of them, in the protocol before spending compute.

1. **Behaviour.** At what point in training can the model continue a story consistently
   with who holds which object, and how much does that point vary across random seeds?
   The test must rule out shortcuts such as recency or word frequency. It must also rule
   out the dataset's own habits: TinyStories is narrow, and its stories usually centre on
   a small child with a parent, most often the mother, where the child tends to hold the
   toy and the parent tends to give or help. A model can score well by guessing from
   those habits without tracking anything. Measure the habits in the training data,
   counterbalance which character holds which object, swap names and roles, and report
   accuracy separately on prompts that go with the habit and against it.
2. **Mechanism.** In a fully trained model, which components carry out the tracking?
   Establish it with causal interventions (activation or path patching, ablation with a
   stated faithfulness measure), not with attention patterns alone.
3. **Universality.** Do models trained from different seeds use functionally equivalent
   components? Define the cross-seed similarity measures in advance, with a
   random-component baseline.
4. **Development.** Does the mechanism appear suddenly or gradually, does behaviour lead
   or follow it, and how does either relate to the loss curve?

## Novelty gate

This is an active area. A first search (27 November 2026) surfaced work you must read and
verify rather than trust this summary: a study of when attention heads emerge across the
nine released seeds of Pythia-14M over 154 checkpoints; a sparse-transformer TinyStories
testbed that releases checkpoints (arXiv 2610.19907); "Shortcut before circuit" (arXiv
2608.24460); "When do attention circuits form?" (arXiv 2606.02378); and the
entity-tracking literature on larger models.

Write `RELATED.md` from sources you actually opened. Then state in one paragraph what
this study adds that the three closest works do not. If you cannot, change the question
before spending compute and record why.

## Research integrity

- **Protocol first.** Commit `PROTOCOL.md` before training: questions, prompt sets,
  metrics, baselines, thresholds, the number of seeds and checkpoints, and what result
  would count against each hypothesis. Deviations are logged with reasons.
- **Beyond TinyStories.** Every finding here is about a small model trained on simple
  synthetic children's stories, and the paper says so plainly. To test whether a finding
  is specific to that data, check whether multi-seed checkpoints of a comparably small
  model trained on general text are publicly released (the Pythia-14M seeds were reported
  to be; verify rather than assume). If they are, run the behavioural test and the
  cross-seed analysis on them too, adapting the prompts to that model's vocabulary.
- **Controls.** Several prompt templates. Names and objects held out from circuit
  discovery and used only for testing. Random-component ablation baselines. Report
  variance across seeds, not the best seed.
- **Numbers are measured.** Every number and figure comes from a script whose raw output
  is committed under `results/`. Null and messy results are reported as they are; a
  clean negative finding is a valid outcome of this study.
- **Citations are verified.** Every reference has a URL or DOI you opened, and every
  claim attributed to a source is checked against its text. No reference from memory.

## Milestones

- **M0 Related work, novelty gate, protocol.**
- **M1 Behavioural test set.** Entity-tracking prompts in the style and vocabulary of
  TinyStories, with shortcut controls, validated on the existing final checkpoint.
- **M2 Training runs.** Retrain the TinyLM architecture on the same data with dense
  checkpoints across several seeds. Reuse the owner's training code and tokenizer by
  copying what you need into this project; do not modify `E:\TinyLM`.
- **M3 Mechanism in one seed**, with causal verification.
- **M4 Across seeds and across training.**
- **M5 Explorer.** A static, self-contained web page that lets a reader step through
  checkpoints and see the behaviour and the mechanism form.
- **M6 Draft.** LaTeX under `paper/`, written last and only from the results files.
  Record the target venue's policy on AI assistance in `paper/VENUE.md`; the draft
  carries whatever statement that venue asks for.
- **M7 Tour.** `docs/TOUR.md`.

## Compute limits

- Local: one RTX 3050 with 8 GB, shared with other projects. Check free GPU memory before
  a run and try again later if it is busy. Analysis and some training fit here.
- Modal: a hard cap of **$9 for this project**. Look up Modal's current prices and choose
  the cheapest GPU that does the job. Every Modal function has a timeout. Before a run,
  append a row with the worst-case cost to
  `E:\Flagships\_orchestrator\modal-ledger.csv`; after it, append the actual. Stop when
  this project's rows reach $9. Invoke Modal as `uv run --with modal python -m modal ...`;
  the login is already saved. An existing deployed app named `tinylm-story-20261125`
  belongs to the owner; leave it alone.
- Size the number of seeds and checkpoints to this budget in the protocol, and say so.

## Ground rules

- **Private and local.** No `git push`, no creating repositories, no uploads, issues,
  emails, preprints or posts. Reading papers, docs and public code is fine.
- **Continuity.** Keep `PROGRESS.md` current: where things stand, what is next, dead ends
  already tried. Commit in small steps. A new session must be able to resume from the
  repository alone.
- **Shared machine.** Other builds run at the same time on this PC (16 cores, 32 GB RAM).
  Cap parallelism at 4 jobs. Keep this project under 8 GB on disk; checkpoints are small,
  so keep them, but store activations only when a script cannot regenerate them quickly.
- **Installs.** Official installers and registries only, in a project environment, never
  the system Python. Do not change security settings.
- **Other folders are read-only**, except the Modal ledger named above.
- **Secrets.** Never print or commit tokens or credentials.
- **Writing.** Use the Humanizer skill for prose: plain, specific, no filler.
- **The owner has to be able to explain all of it.** `docs/TOUR.md` covers the question,
  each method from first principles (what patching is and why it shows causation), each
  figure, the limits, and 25 questions a reviewer would ask, with answers.

## Status report

End every session with: the milestone reached, the main findings so far with the script
behind each, Modal dollars used so far, what is unverified, and the next three steps.

## Bandwidth (added 27 November 2026; this overrides anything above that conflicts)

The owner's internet connection is metered and expensive. Downloads to this PC are now
the scarcest resource in the project.

- **Reuse what is on disk.** Before downloading anything, check whether it is already
  here: this project's folders, the shared model cache `E:\Flagships\_cache\hf`, and the
  shared package cache `E:\Flagships\_cache\uv` (set `UV_CACHE_DIR` to it; do not use a
  per-project package cache, and do not create a new environment when an existing one
  will do).
- **Download what the work truly needs, and nothing else** (updated 27 November 2026 by
  the owner: do not let saving bandwidth seriously hold up progress, but do not waste
  it). The owner has about 15 GB left for everything they do. A download is justified
  when the project cannot move forward without it and there is no copy on disk and no
  way to do the step on the cloud side. It is waste when it duplicates something already
  here, when a smaller artefact would do, or when it is a convenience. Think twice above
  500 MB, and for anything above 2 GB record it under "Waiting for the owner" in
  PROGRESS.md instead of fetching it.
- **Move heavy data to the cloud side.** Where this project is allowed to use Modal,
  fetch large models and datasets inside Modal and bring back only results, so the bytes
  never cross the owner's connection. Where it is not allowed to use Modal, this rule
  limit simply applies. Results and model files brought back from Modal count toward it: bring back the smallest artefact that does the job (scores, logs, a quantized or half-precision model), never raw checkpoints or datasets.
- Record every download over 20 MB (what, size, why) in PROGRESS.md.
