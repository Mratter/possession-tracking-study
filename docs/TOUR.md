# Reading the possession study

This tour is for someone who has to explain and defend the project without having run it. Every number below is taken from a committed result file or from the compiled paper, which is itself built from those files. Where a number lives is listed in the last section.

## 1. The question and the behavioural test

Two children each hold an object. Then they either keep their things or trade them, and the story stops just before the noun for what a named child now holds:

> One day, Rose had a ring and John had a coin. They kept their things. Now Rose was holding the ____
>
> One day, Rose had a ring and John had a coin. They traded their things. Now Rose was holding the ____

Both versions mention the same two nouns once each, in the same order. Only the event word differs, and the right answer flips (ring after a keep, coin after a trade). These two stories form a **keep/trade pair**.

The model reads the prefix and assigns a score, a logit, to every possible next token. We subtract the wrong noun's logit from the right noun's logit. This is the **margin**; a positive margin counts as correct and a tie counts as a failure.

**Why complete pairs are scored.** A model that always prefers "ring", always names the last-mentioned noun, or always returns the queried child's original object gets exactly one member of every pair right. That is 50% of individual items and 0% of complete pairs. Getting both members of a pair right requires reversing the preference in the right direction when the event changes. Independent fair guesses would solve a quarter of pairs.

**The pass rule** was fixed before any model was scored: at least 60% correct on keeps, at least 60% on trades, at least 40% of complete pairs, and a positive mean margin in each of three templates. The test split holds 384 stories in 192 pairs: two name pairs, two noun pairs, both orders of names and nouns, three templates, two queried children, and a delay of zero or two neutral sentences.

**Who fails and who passes** (test split, 192 pairs; from `results/modern/summary.json` and the paper):

- The owner's 10.5M-parameter TinyStories model and three retrained seeds never passed at any of 66 saved checkpoints. The three new finals averaged 49.22% correct, and the best complete-pair score at any save was 16/192. The owner pilot got 194/384 items and 9/192 pairs. It preferred the same noun in both members of 176/192 pairs.
- Public Pythia finals up to 12B failed. Pythia-12B solved 39/192 pairs. Pythia-410M answered 164 keeps but only 40 trades: it mostly assumes nothing changed.
- Qwen2.5-0.5B base: 140 keeps, 68 trades, 16 pairs. It fails.
- **Qwen2.5-1.5B base: 169 keeps, 179 trades, 156 pairs (81.25%). It is the smallest Qwen release that passes.** Every larger Qwen size passed, base and Instruct (for example 7B base 161 pairs, 14B base 121).
- SmolLM2 base and Instruct failed at 135M (9 and 12 pairs) and 360M (33 and 61 pairs). **SmolLM2-1.7B passed: 115 pairs base, 97 Instruct.**

Ten of the sixteen modern finals passed. A pass shows a reliable preference between two supplied nouns on these short stories. It does not show that a model would narrate the trade unprompted, or that it holds a general world model; a rule combining syntax, order and the event verb could also pass.

The explorer (`explorer.html`) shows ten whole test pairs, chosen at evenly spaced positions in the fixed item order, with every model's choice.

## 2. Activation patching, recovery and the clamp, on one real pair

**Activation patching.** Run the keep story and save the model's internal state. Run the trade story and save its state too. Now rerun the keep story, but at one place (one block's output at one token, or one head's output) replace the saved keep value with the trade value. Everything before that point is the keep computation, and everything after it is recomputed. If the answer moves toward the trade answer, information sufficient to move it was carried at that place. Because we change one thing and hold everything else fixed, the shift is a causal effect of that one replacement, not a correlation.

**The worked pair** is from `results/event/Qwen2.5-1.5B-map-fresh.json`, template 0, fresh words, Qwen2.5-1.5B:

- Keep story (Rose is asked): margin +3.07 for ring over coin.
- Trade story: margin +3.82 for coin over ring. Seen from the keep story's orientation, that is −3.82.
- The whole-story contrast for this pair is 3.07 − (−3.82) = 6.89 logits. That is how far the answer would move if we swapped in the entire trade story.

Now replace only the final token's residual vector (the running representation at "the") after a given block with its value from the trade story, and rerun the keep story from there:

| Patched after block | Keep-story margin | Recovery for this pair |
|---|---|---|
| 10 | +3.17 | −1.3% |
| 15 | −0.74 | 55.2% |
| 17 | −3.10 | 89.6% |
| 19 | −2.32 | 78.3% |

**Recovery** is (clean margin − patched margin) / contrast. Patching the verb token's vector after block 5 instead gives 83.8% for this story. In the maps, recovery is computed from means over all stories in both directions (keep into trade and trade into keep), not per pair. A site counts as sufficient if it recovers at least 50% on average and moves the margin the right way for both queried children. Contrasts below 0.10 logits are treated as too small to divide by.

**Effect remaining after a clamp.** To ask whether a set of components is necessary, set their outputs to the midpoint of the keep and trade values, in both stories. If those outputs were the only route for the trade, the two stories would become identical at that point. They would then prefer the same noun, and since the stories need opposite answers, their margins would sum to zero.

For this pair, the clamped margins were +1.05 (keep) and +3.12 (trade), from the four-head circuit's clamp in `results/event/Qwen2.5-1.5B-edge-fresh.json`. Their sum 4.18 over the contrast 6.89 gives 60.6% remaining. Most of the trade effect got around the clamped components.

## 3. Where the trade information goes (localisation)

Every residual vector at every block and token after the verb was patched from the opposite-event story. That is the **map** in Figure 1 of the paper and in the explorer. Round 1 used 8 pairs per template; round 2 repeated it on 80 fresh pairs per template (`results/power/summary.json`). The two templates are template 0, *kept/traded*, and template 2, *keep/swap*, where one word changes the event.

Qwen2.5-1.5B, 28 blocks numbered 0–27:

- **At the verb, early.** In "swap" the verb's vector alone is sufficient through block 12 (and at block 14). In "traded" it is sufficient only up to about block 8 (49.5–53.6% in blocks 4–8), then falls to 34–36% in blocks 11–14.
- **No single token in between** qualifies, in any map, on discovery or fresh words. The best "traded" interior cell is "their" at block 4, at 39.4% [36.7, 41.9]; the best "swap" interior cell is 10.4%.
- **At the final token** the trade effect first passes 50% at block 17 in "traded" (bootstrap range 17–17) and block 15 in "swap" (15–16).
- **The queried child.** Patching from the story that asks about the other child first suffices at the final token at block 18 in both templates.
- **The specific nouns.** Patching from a story with the two initial nouns reversed first suffices at the final token only at block 23 in both templates.

So the final position knows a trade happened by block 15–17, and which child is asked by block 18. Only from block 23 does it hold the information in a form that decides which noun wins.

**The split in "traded", found by joint patching.** In blocks 9–15 of "traded", neither the verb nor the final token alone suffices. We patched sets of positions together from the opposite story (`results/power/summary.json`, field `joint`):

- The verb alone carries 34–50%.
- The seven tokens after the verb ("their things. Now [name] was holding"), patched together, carry 50.4–58.3% in blocks 5–16 (block 11: 58.3%, CI 56.8–59.8). They are the smallest qualifying set in blocks 9–15.
- The verb plus those tokens carries everything.
- Sets built from the verb, the queried name and the final token reach at most 48.5% in blocks 9–15.

In "traded", then, part of the event stays on the verb and part is copied onto the following words, and the final position gathers it between blocks 15 and 19. In "swap" the verb alone holds it until the final token takes over.

The same verb-then-final shape appears in SmolLM2-1.7B (verb sufficient up to block 11 of 24, final from block 15 or 12) and in the failing Qwen2.5-0.5B. In 0.5B the contrasts are only 0.41 and 0.60 logits and no fresh pair was solved.

## 4. The registered negative: no circuit passes

**The criterion**, registered before the first map (commit a7e873f): a circuit must, on fresh names and nouns and in both templates:

- recover at least 50% of the event contrast through its route;
- leave at most 20% (absolute) after the midpoint clamp;
- beat the 95th percentile of 39 matched random circuits on both the route effect and the contrast removed.

**The four-head circuit** came from the direct route the map suggested. We changed only the verb's keys and values at a block, kept the final token's own query, and measured each final-position head's response. The heads chosen on discovery words were:

- "traded": heads 1 and 4 in block 15, and heads 5 and 7 in block 16;
- "swap": heads 2 and 4 in block 15, and the same two block-16 heads.

Each set had four later receivers.

- **On 8 fresh pairs**, it recovered 47.5% in "swap" and 5.3% in "traded".
- **On 128 fresh pairs** (16 new name/noun groups), it recovered **30.0% [28.1, 31.9]** in "swap" and **7.0% [6.2, 7.9]** in "traded". After the clamp, 2.9% and 51.8% remained.

**Why 47.5% became 30.0%.** Eight pairs from one name pair and one noun pair give a noisy ratio. The 47.5% came from a single word set where the circuit happened to do well; across 16 word sets the average is lower and the interval is tight. A near miss on 8 pairs was not evidence of a near pass. Nothing was refitted between the two numbers: the same frozen heads were tested.

**The strict route.** In round 2 we added eight heads per template, found by screening every final-position head on a 32-pair discovery set, and tested the extended circuit with a **strict route**. Circuit heads at the final position take their trade-story values. Receivers are recomputed. **Every other head and MLP at the final position is held at its clean value.** This asks whether the circuit alone, with nothing else at the final position allowed to respond, reproduces the effect.

It recovered 4.1% [2.8, 5.4] ("traded") and 0.5% ("swap"). The original four heads under the strict route gave at most 0.3%.

The strict route cannot pass for a circuit that leaves out the late readout. The answer depends on the specific nouns only from block 23, and those late components were held clean. A circuit made only of heads in blocks 11–22 can change the residual stream, but nothing downstream is allowed to turn that change into a noun choice. The strict result therefore shows these heads are not a self-contained mechanism; it says little about whether they matter.

The clamp tells the other half. Clamping the 16 extended-circuit units left 1.4% and 1.6% of the contrast, so they are jointly close to necessary. But random sets of matched units from the same blocks also removed a lot: the random 95th percentile removed 2.16 of 5.17 logits in "traded" and 2.29 of 2.74 in "swap". The final position in blocks 11–22 is a broad bottleneck.

On the three long battery templates, with and without delay, an activation patch of all 24 union units recovered 92.8–107.9% (Table 7 in the paper). Random sets in the same blocks also recovered most of the effect, so this shows the units sit where the event passes, not that they compute it.

## 5. The secondary analysis: how concentrated is it?

This was registered (commit f40ee14) as a separate claim, not a new pass/fail for "a circuit". The primary negative stands.

- **Pool:** all 221 units at the final token in blocks 11–27, that is 12 heads plus one MLP per block.
- **Ranking:** on the 32 discovery pairs per template only, by patching each unit alone from the opposite story. This was a full sweep, not attribution patching.
- **Curves:** on the 128 fresh pairs only. The top k units and 39 random k-sets were patched together, for k = 1, 2, 4, 8, 16, 32, 64, 221.
- **Patch definition:** unlike the strict route, the rest of the model is recomputed, so late components can respond.
- **Sufficiency:** keep stories receive trade outputs. **Remaining:** trade stories receive keep outputs.

Results (`results/decomp/summary.json`, Table 8):

| | "traded" | "swap" |
|---|---|---|
| Smallest k with ≥50% sufficiency | **2** (bootstrap 2–2): block-17 MLP + block-19 head 11, 70.5% [68.0, 73.2] | **1** (1–1): block-17 MLP alone, 62.7% [58.9, 66.7] |
| Same, random median / random 95th percentile | 64 / 32 | 64 / 4 |
| Smallest k with ≤20% remaining | **16** (16–16): −1.6% [−4.3, 0.9] | **8** (4–8): 11.1% [7.5, 14.5] |
| Same, random median / best 5% of random | never below 221 / 64 | never below 221 / 64 |
| Make-up of that top-k set | 3 MLPs (blocks 16–18), 13 heads (blocks 15–23, 27) | 2 MLPs (16, 17), 6 heads (blocks 15–22) |

By the registered rule the effect is concentrated at grid resolution in both templates. Head 4 in block 15, head 7 in block 16 and head 11 in block 19 are in both templates' top sets.

**The precise limit.** Each patched output is the full trade-story value, so it already contains everything the model computed upstream about the trade. The test shows that, at the final position, a handful of outputs (above all the block-17 MLP) already carry what the later blocks need. It does not show what computes the event from the verb, or what the MLP does with its input. It locates where the information sits, not the mechanism.

**Why the earlier rounds missed the MLP.** Every earlier component search screened attention heads only: the three-head screen ranked heads and MLPs but at noun-swap donors, while the verb-edge and all-context searches ranked heads, because they asked which heads read the verb. MLPs entered only as receivers, and the screen chose none at block 17.

**Who copies the trade off the verb** (optional, "traded", discovery only): among heads at the seven words after the verb in blocks 4–11, head 2 in block 4 at "their" has the largest single effect (0.61 of 3.65 logits). No other head exceeds 0.16.

## 6. Research discipline

**Order of registration and runs** (git, 27–28 November):

1. 0bf8537 registered the modern positive controls before any modern score. aa9e453 registered the event-only specificity check before the causal runs.
2. a7e873f registered the residual map and path tests. The first map ran in fb06908.
3. 937abf3 registered the direct verb-to-readout route after seeing the discovery map and before any fresh-word result. 9bfbe88 added the readout controls.
4. 61e73cf logged the resumed session before the fresh verb-edge tests were read.
5. bcd418c registered the powered round. The code followed in bbaf996, and the head selection was frozen in dc3ae2b before any fresh circuit ran.
6. f40ee14 registered the decomposition. The ranking and random sets were frozen in 0a1c2bf before the fresh curves ran.

**Logged deviations** (all in `PROTOCOL.md`):

- Version 2 replaced TinyLM interventions with a size screen after the pilot and the Pythia-14M seeds failed.
- A transfer-battery generator bug duplicated 32 rows; it was fixed and the affected evaluations were rerun.
- " father" splits into two tokens, so the transfer battery uses " mom"/" dad".
- The 0.5B verb-edge transfer rounded a receiver into the sender window, so receivers were moved to the first block after it.
- The powered map stage hit its 2,400 s limit and returned nothing. It was rerun as a resumable stream.
- That stream was preempted by Modal after one group, and resumed. One resume failed on a comparison bug before measuring anything.
- Ten of 16 fresh groups (80 pairs per template, above the registered 64) were mapped within budget. Circuits used all 128 pairs.
- Earlier, one round-1 map worker failed on a missing import before measuring.

**Money.** The project cap is $9. Posted Modal charges total **$2.72** (`results/modern/billing.json`). By round:

- Verb-edge continuation: $0.036.
- Powered round: $1.449. Its runtime estimate was $1.92 against a $2 cap, and the timed-out map stage alone posted $0.45.
- Decomposition: $0.417.

No cap was exceeded, but the powered round came close because of the timeout. Weights never left Modal. The only local download over 20 MB was a 44 MB transformers wheel installed into a scratch folder, for a CPU smoke test of the remote code on a tiny random model.

**Never verified:**

- the six unmapped fresh groups;
- a ranking on more than 32 discovery pairs per template;
- any model other than Qwen2.5-1.5B at the 128-pair scale;
- blocks 23–27 as a mechanism (what turns the event into a noun choice);
- path-level roles of the block-17 MLP and block-19 head 11;
- longer or multi-step stories.

## 7. Twenty-five questions, with honest answers

1. **What exactly is measured?** A choice between two supplied nouns at the end of a fixed prefix, scored by the logit margin. There are 384 test stories in 192 keep/trade pairs.
2. **Why count complete pairs instead of accuracy?** Any fixed preference gets half the items. Only reversing the choice when the event changes solves a pair.
3. **Could word frequency or recency explain a pass?** Both nouns occur once, in counterbalanced orders. Recency, first mention and the original owner each score exactly half the items and no pairs.
4. **Is "smallest that passes" a parameter threshold?** It is the smallest observed pass on a discrete grid of public releases: 1.5B for Qwen2.5, 1.7B for SmolLM2. Untested sizes, other wordings or other seeds could differ.
5. **Why did the TinyStories models fail?** They mostly kept one preferred noun per pair; a held-out-template word preference predicted up to 97.4% of one final's choices. The data and size differences are confounded, so we cannot say which matters.
6. **Why short templates for the mechanism work?** In templates 0 and 2 one word changes the event, so keep and trade stories align token for token and every position can be patched. The longer template's update differs in length.
7. **What does a 50% recovery at a cell mean?** Swapping that one vector moves the answer, on average, at least half as far as swapping the whole story, and in the right direction for both queried children.
8. **Is "no circuit found" just a weak search?** Partly. We searched heads at the final position in two ways, by verb-only and all-context keys and values, plus a residual-site route, all with fixed sizes. We did not search components at the words after the verb, interactions, or the late readout. Within what was searched, the result is firm on 128 pairs. Outside it, the search is incomplete, and the paper says so.
9. **Why did 47.5% shrink to 30.0%?** It was measured on 8 pairs from one name and noun pair. The same frozen heads on 16 word sets give 30.0% [28.1, 31.9]. Small samples overstate near misses.
10. **Isn't the strict route rigged to fail?** It cannot pass for a circuit that excludes the late readout, and none of the tested circuits included it. We report it as showing that those heads are not self-contained, not as evidence that they are irrelevant.
11. **Isn't patching one MLP output carrying everything upstream?** Yes. The block-17 MLP's trade-story output contains whatever earlier blocks computed. The decomposition locates where the information sits at the final position; it does not show that the MLP computes the trade.
12. **Then what does "concentrated" add?** Random sets of the same size need 64 units to move half the effect, while two ranked units move 70.5%. Information at the final position is not spread evenly; a few outputs carry it.
13. **Why should I trust a result chosen after two failed rounds?** The decomposition was registered with its own claim and decision rule (f40ee14) before it ran. Ranking used discovery pairs only, and the fresh curves were computed once. The primary negative is unchanged. The risk that remains is that this analysis was chosen because earlier ones failed, so it is reported as secondary.
14. **Why were MLPs missed before?** The verb-edge and all-context searches looked for heads that read the verb, so MLPs entered only as receivers.
15. **Are the random baselines fair?** Circuit controls were matched by count, type, role and nearby blocks. Decomposition controls were uniform over the same 221-unit pool. Both are reported with medians and percentiles.
16. **What are the confidence intervals over?** Keep/trade pairs, 2,000 bootstrap resamples, resampling numerator and denominator together.
17. **Would this replicate on another model?** The coarse map (verb early, final token mid-depth, no single interior token) replicated in SmolLM2-1.7B and in Qwen2.5-0.5B. The circuit tests and the decomposition were run only on Qwen2.5-1.5B.
18. **Does the failing 0.5B have the same route?** Its map has the same shape, but its event contrast is small (0.41 and 0.60 logits) and the transferred circuits had no effect. The route may exist without being strong enough to flip the answer.
19. **Is the "traded" split real or a tokenisation artefact?** The seven words after the verb jointly carry 50–58% in blocks 5–16 on 80 fresh pairs with tight intervals, while the verb alone falls to 34–36%. Which positions matter individually is not resolved; only head 2 in block 4 at "their" stands out.
20. **Could the queried name be doing the work?** Query-donor patches at the final token suffice only from block 18, after the trade effect, and verb-plus-name sets never suffice in blocks 9–15.
21. **Why no attribution patching?** A full sweep was affordable (221 units × 4 groups × 2 templates) and avoids the linear approximation.
22. **What did the long templates show?** That patching the 24 units from the full opposite story moves 93–108% of the answer on all three templates and both delays. Random sets also moved most of it, so this is weak evidence.
23. **How much did it cost, and was the budget respected?** $2.72 posted of $9. One stage timed out and one was preempted; both are logged, and the work resumed from saved groups.
24. **What would you do with ten times the budget?**
    - Trace the paths into and out of the block-17 MLP and block-19 head 11 (what they read, what reads them).
    - Search blocks 23–27 for the noun-choice readout and test a circuit that includes it.
    - Rank on hundreds of discovery pairs and map all fresh groups.
    - Repeat the decomposition on SmolLM2-1.7B and Qwen2.5-3B.
    - Use multi-step and interrupted trades to see whether the same units track repeated updates.
25. **What is the one-sentence result?** Qwen2.5-1.5B moves the trade from the verb, partly via the following words, to the final position by blocks 15–17, where a few outputs led by the block-17 MLP carry it to a readout that settles the noun from block 23; no tested circuit explains how.

## 8. How to rerun and where the numbers live

Run `check.py` with the project interpreter and at most two numerical threads:

```
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='1'
E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe check.py
```

It replays the pilot, verifies the raw records and the round-1 event summary, and checks the compiled PDF against the recorded source hashes. The explorer audit is `node verify_explorer.cjs <edge-profile-dir>`, run against a headless Edge started with `--remote-debugging-port=0`.

| What | Result file | Scoring script | Paper |
|---|---|---|---|
| Behaviour, all models | `results/modern/summary.json`, `results/modern/behavior/` | `modern_results.py`, `summarize_behavior.py` | Tables 1–3 |
| Three-head test | `results/modern/causal/` | `modern_results.py` | Table 4 |
| Round 1 maps and circuits | `results/event/*.json` → `summary.json` | `event_results.py`, `event_display.py` | Figure 1, Table 5 |
| Powered maps, joint sets, circuits, long templates | `results/power/*.json`, `maps.jsonl` → `summary.json` | `power_results.py`, `power_display.py` | Tables 6–7 |
| Decomposition | `results/decomp/rank.jsonl`, `curves.jsonl`, `plan.json` → `summary.json` | `decomp_results.py`, `decomp_display.py` | Table 8 |
| Modal charges | `results/modern/billing.json` | `modern_billing.py` | — |

Wordings are in `prompts.py`, `family.py` and `event_power.py`. Registrations and deviations are in `PROTOCOL.md`. `build_explorer.py` rebuilds `explorer.html`, and `typeset.py` (run through `modern_runs.py`) compiles the paper on Modal.
