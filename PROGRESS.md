# Study status, 27 November 2026

The registered negative branch is complete through M7. All three TinyLM trainings finished. All 66 behavioral checkpoints and their role controls are recorded. The local GPU is released. No training or intervention jobs need resuming. Protocol v2 at d11edb4 precedes the public size screen.

## Findings

- On the owner's final TinyStories model, 194/384 object choices were correct. It kept the same preferred noun after a change of ownership on 176/192 pairs and solved both versions on 9/192. The two candidates received 80.32% of the next-token probability on average. All four simple copy controls passed. See assay.py, results/pilot.json and check.py.
- In 110,558 packed training stories, 31,737 mentioned both a parent word and a child word. The explicit toy-holding pattern matched 15 child and 2 parent subjects. Giving verbs followed parent and child words 14.67 and 1.31 times per 1,000 mentions respectively. These counts miss names and pronouns, and giving includes acts such as giving a hug. The data do not establish that most stories centre on both roles. See corpus_habits.py and results/corpus-habits.json.
- The pilot preferred the correct object on 96/192 family items when the child held the toy and 97/192 when the parent held it. On the corrected role-answer items it identified the recipient on 14/16 parent-to-child transfers and 3/16 child-to-parent transfers. A lexical preference for the answer "child" could produce this asymmetry. See family.py, assay.py and results/pilot-family.json.
- Three public Pythia-14M final seeds scored 50.00%, 50.78% and 50.00% on held-out neutral-role prompts, sample SD 0.45 percentage points. Both members of a pair were correct on 0, 9 and 0 of 192 pairs. The donor contrasts were 0.00164, 0.02520 and 0.00093 logits. All fall below the registered 0.10 minimum for a recovery ratio. No pair's selected-component profile correlation cleared its matched random 95th percentile. The data do not establish a common possession mechanism. See pythia.py, intervene.py, compare.py and results/pythia-comparison.json. The public-model comparison changes architecture, tokenizer and training budget along with corpus.

## Decisions and corrections

The protocol at 7f697fb precedes all project model runs. The owner checkpoint is seed 407 from the story run, not the nearby books experiment. The owner added corpus-role controls and the general-text comparison after the original pilot had been scored and around launch of the first local seed. The dated amendment records what was known. The story tokenizer splits the answer " father", so the transfer prompts use " mom" and " dad".

An initial generator introduced the parent first regardless of name order. It produced 32 distinct prompts across 64 transfer rows. Commit 762acb3 preserves the first evaluations. Commit 96b1dee corrects mention order. Every affected pilot and public-model split was rerun, and check.py verifies uniqueness. The transfer wording correction was made after seeing those initial scores.

All Pythia files came from EleutherAI's pinned public revisions. A TLS failure interrupted retrieval of seed 3's tokenizer. Its Git blob ID matched seed 1's downloaded tokenizer; we reused that verified file. results/pythia-sources.json records the publisher metadata so cached reruns can proceed offline. The cached-token optimization for Pythia changed some candidate margins at the third decimal place; its interventions use full fp32 forwards throughout. TinyLM's cached readout is checked against a full forward. Replacing every final-position component with its donor value recovers the donor margin.


## Version 2 results

The three TinyLM finals scored 189, 186 and 192 of 384. Mean accuracy was 49.22%, sample SD 0.78 percentage points. Both stories were correct on 11, 12 and 4 of 192 pairs. None of the 66 local saves passed. The highest complete-pair count at any local save was 16. All training, loss and behavioral histories remain available. behavior_local.py, summarize_behavior.py and check.py produce the records.

The lexical rule fits one winner per noun pair using the other two templates. It predicted 60.2%, 63.5% and 97.4% of final TinyLM choices, compared with 60.7%, 50.5% and 52.6% for last mention and 49.7%, 50.0% and 49.5% for the queried child's original noun. For Pythia-14M seeds 1 to 3 the lexical rule predicted 100%, 90.4% and 100%. These rules overlap. See results/behavior-v2.json.

The nine new public finals span 31M through 12B. All missed the registered pass criterion. At 410M the initial-owner rule predicted 82.3% of choices. Keep accuracy was 164/192 and trade accuracy 40/192. At 12B the model solved 39/192 complete pairs, chose the same noun on 151, and reversed the wrong way on two. Keep accuracy was 137/192 and trade accuracy was 92/192. The nine records in results/scale contain the exact revision, license, both logits and candidate probability mass. See cloud_scale.py and scale_screen.py.

### Scope and deviations

The old CPU queue had completed nine seed-1701 sensitivity evaluations, including the final, before it was stopped. Preserve them as partial measurements. No behavioral pass qualified for a public intermediate-checkpoint or causal run. Earlier transient public behavior, a passing scale elsewhere, and cross-seed equivalence of a successful circuit remain unverified. Neither the paper nor the explorer assigns an onset. The model sizes above 410M have only the main seed in this screen. The owner pilot uses its own split.

The first Modal app failed at worker import because a local environment variable was absent remotely. The app was stopped and the worker default corrected. The repeated 31M evaluation succeeded. The ten app-level charges, including the failed launch, are in results/modal-billing.json. Modal reported $0.29164716 on reconciliation; the ledger's posted rows supersede wall-time estimates for the same launch. The T4 fits through 2.8B in fp32. The larger jobs used L40S and A100-80GB for weight and inference workspace. None of these launches trained a model.

### Bandwidth and waiting for the owner

All public weights and remote Python packages for this sweep were fetched inside Modal. The nine result files returned total 1,838,931 bytes. No checkpoint or individual download over 20 MB came to this PC. The local Modal client used the shared uv cache offline. Nothing awaits a download. The owner's explicit session limits were respected.

### Reproduction and handoff

Use the existing E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe in the repository. Set OMP_NUM_THREADS=2, MKL_NUM_THREADS=2, RAYON_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. Run check.py, build_explorer.py and paper_tables.py in that order to verify the data and regenerate the reader artifacts. The checker hashes all 66 weight files and replays the owner pilot. Public reruns require the separately budgeted Modal launcher. The private paper is paper/main.tex, with tables.tex in the same directory. The owner tour is docs/TOUR.md and the offline explorer is explorer.html. A headless Edge check changed the seed and checkpoint and verified the displayed data. The LaTeX draft has source checks only; a TeX engine was unavailable locally.

### Next three steps for the owner

1. Read the 12B row alongside the 410M row in the explorer to review partial updating and initial-owner preference.
2. Review the draft, particularly the interpretation of the single-seed scale screen and the AI-assistance disclosure.
3. Decide whether to close the study here or authorize a new protocol with a different task or suite. No follow-on compute is scheduled.
