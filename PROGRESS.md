# Research log

27 November 2026. M0 complete. Read the primary papers in RELATED.md, identified the historical TinyStories run (seed 407, step 12288), and froze the experiment in PROTOCOL.md and prompts.py. The nearby books run uses another corpus and tokenizer. Use only the story assets.

The project started with AGENTS.md and an existing empty Git repository. No check script or previous results existed. Next implement the check script, validate the pilot on its own vocabulary, then run the three local seeds. Test vocabulary remains reserved for frozen comparisons. Modal spend is $0; no project ledger rows or launches. No behavioral or causal results yet.

M1 complete. The frozen pilot (assay.py) preferred the correct noun on 194/384 prompts but got both versions right on only 9/192 pairs. All four copy controls succeeded. The two nouns together received 80.32% of full-vocabulary probability on average. Each event scored 97/192. The simple single-choice baselines get 50%. check.py replayed the logits on CPU and verified prompt balance. Full rows are in results/pilot.json; aggregates are in results/check.json. Keep this negative pilot and run all registered seeds.

The owner expanded the brief during this session. The dated protocol amendment adds explicit family-role controls, training-corpus counts and a general-text replication. The original pilot results were already known. EleutherAI's final revision endpoints resolve for Pythia-14M seeds 1, 2 and 3. No role-labeled or public-model scores were inspected before the amendment.
