# Reading the possession study

Open explorer.html and choose Pair 1 in the item menu. Read the keep version and the trade version before looking at each model's noun. The menu contains ten whole pairs spread evenly across the test in generation order. Each model saw the same text, including the instruction-tuned models. The owner pilot was scored separately on these twenty items for this comparison.

To explore training, select a TinyLM seed and move the checkpoint slider. The horizontal axis is optimizer step, so the earliest measurements are close together. The teal line counts correct continuations. The purple line counts story pairs in which both continuations are correct. The lower plot shows validation loss in nats per token on the same step axis. The marker on each plot follows the slider. The table below the chart compares three ways to guess the model's choice. Each column has the same denominator within a row.

## Work through one pair

Mia has a stick and Jack has a rock. If they keep their things, Mia should still have the stick. If they trade, Mia should have the rock. Both objects occur once, in the same order, before the update. The model reads the story up to the article before the missing noun. It assigns a score, called a logit, to each possible next token. Subtract the wrong noun's score from the right noun's score. A positive difference counts as correct. A model that always prefers stick gets one member right in every pair yet solves zero pairs.

## What an intervention measures

A donor story exchanges the two nouns at the beginning. Read both stories, save a component's output on the donor, and run the original again while replacing that output at the last prefix token. Everything else up to the replacement follows the original computation. A change in the answer score measures a causal effect of this replacement. A head contributes through part of an attention layer's output. An MLP transforms the current token representation. Zero ablation removes the chosen outputs. Both operations can disrupt ordinary noun prediction. We require reliable behavior before interpreting either as evidence for a tracking mechanism.

Divide the mean patch-induced score change by the difference available from replacing the entire story with its donor. A near-zero denominator can turn noise into a large recovery fraction. The protocol sets a minimum contrast of 0.10 logits. Discovery and evaluation have separate vocabularies. The selected three components must outperform sets of random components with the same mixture of heads and MLPs. The initial 14M comparisons and the interrupted seed-1701 analyses are preserved under results/causal.

## Read the two modern-model tables

In the behavioral table, compare the Qwen2.5 base rows at 0.5B and 1.5B. Correct trades rose from 68 to 179 out of 192. Correct keeps also increased. Both tests and the complete-pair requirement matter because a model that always assumes a trade can answer every trade correctly. SmolLM2 independently passed at 1.7B in both tuning conditions. These releases show that the unchanged prompts can elicit the expected choices. They leave open how an individual human reader interprets each sentence.

In the causal table, read the selected effect next to the 95th percentile of the 99 random sets. At 1.5B the noun-swap patch cleared that comparison but recovered only a quarter of the whole donor effect. The model still passed after the three heads were zeroed. Switching the donor from keep to trade while leaving both nouns in place also produced a smaller effect than the random threshold. The heads influence the noun score. They do not, on this evidence, explain the ownership update. At 0.5B the three heads were selected independently and their effects describe a failing model.

## Questions a reviewer could ask

1. **What is the unit of behavior?** A strict choice between two supplied nouns. Each test checkpoint sees 384 prompts grouped into 192 keep/trade pairs.
2. **Does fifty percent imply random sampling?** A deterministic word preference can produce exactly half correct. Evaluation uses logits directly.
3. **Why score complete pairs?** The correct answer flips under the update. Solving both requires reversing the model's preference in the right direction.
4. **Can mere mention frequency work?** Both nouns occur exactly once. Reversing their order across items also balances first and last mention.
5. **How is lexical agreement measured?** Learn which noun wins more often within each unordered pair on two templates. Predict the third, rotating through all three.
6. **Does agreement establish the cause of a choice?** Several rules can predict the same answer. The measurements describe choices. A causal account needs interventions.
7. **Does a new template also hold out nouns?** The lexical analysis deliberately shares nouns. The circuit discovery and test splits hold out both names and nouns.
8. **Could one template carry the result?** The pass rule requires a positive average margin in each template as well as event-specific and paired success.
9. **Why score both events separately?** A model that binds objects correctly at the start might ignore a trade and succeed only on keep stories.
10. **What counts as passing?** At least 60% correct on each event, at least 40% of complete pairs and positive mean margins for every template.
11. **Why delay the query?** Two neutral sentences separate the update from the question on half the items. This compares two fixed distances.
12. **What does a copy control show?** It tests lexical recall when only one candidate has appeared. It cannot test which person owns it.
13. **Where do the family priors come from?** corpus_habits.py counts role words and explicit action patterns in the actual TinyStories training stream.
14. **Can these counts identify every parent and child?** Names, pronouns and implicit actions escape the patterns. Per-mention rates describe a narrow observable subset.
15. **Can same-role stories test parent biases?** The separate family battery swaps roles, name order and ownership, and scores child-holds-toy and parent-holds-toy cases.
16. **What distinguishes model size from training domain?** Within Pythia we compare a public pretraining series. Across TinyLM and Pythia, data, tokenizer, architecture and training length change together.
17. **What varies across local seeds?** Initialization, shuffled windows and dropout vary together. The architecture, dataset and training horizon are fixed.
18. **Does the seed SD generalize to all runs?** Three seeds give descriptive variation. The owner pilot uses another split and stays outside the estimate.
19. **Can the sweep prove a minimum parameter count?** It can identify a smallest observed pass on a discrete grid. Untested sizes, prompts and seeds could behave differently.
20. **What if tracking appears and disappears?** Final screening can miss transient behavior. The local checkpoint trajectories test for sampled reversals.
21. **How precisely can onset be dated?** The protocol requires two consecutive passing saves and uses the preceding failure to bound onset. Qwen supplied only one distinct base weight file at 1.5B. The observed size boundary cannot date a change during pretraining.
22. **How do mechanisms compare across seeds?** Compare the pattern of patch effects across template, event and delay against matched random sets. Matching head indices alone is weak evidence.
23. **What does a missing recovery value mean?** The denominator can be too small, or the intervention may never have been run. The explorer distinguishes these cases.
24. **Does lower validation loss imply better tracking?** Loss averages over all predicted tokens in a story stream. The paired assay isolates a particular ownership decision.
25. **What can a negative result rule out?** It rules out passing the registered readout at the measured checkpoints. A different readout, training distribution, query wording or generated story needs a separate experiment.

## Audit trail

The wordings are in prompts.py and family.py. Protocol v2 explains why failing finals ended the intervention queue. For each checkpoint, behavior_local.py or cloud_scale.py records both noun logits. summarize_behavior.py derives the choice agreements and trajectories. check.py replays the pilot and verifies the raw records. build_explorer.py embeds local results into the single HTML file.

The modern extension uses cloud_modern.py for behavior, modern_patch.py for interventions and modern_results.py for checks and item choices. In each causal JSON, the discovery, test and event fields contain compressed NumPy arrays encoded as base64. modern_results.py shows how to read them and independently verifies their order, endpoint checks and selection. modern_tables.py rebuilds the tables, and typeset.py records the LaTeX source and compiled PDF hashes.
