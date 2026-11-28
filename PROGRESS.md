# Possession study

**Milestone.** Three registered mechanism rounds on Qwen2.5-1.5B are complete and in the paper (paper/main.pdf, 9 pages) and explorer.html. check.py and the Edge audit pass. Primary result: no tested circuit meets the criterion. Secondary result: under activation patching the final-position effect is concentrated in a few units.

**Round 1 (results/event, event_results.py).** Event at the verb early, at the final token from block 15-18, never at one token in between; same shape in SmolLM2-1.7B and the failing 0.5B.

**Round 2 (results/power, power_results.py).** 128 fresh pairs: verb-edge circuit 30.0% [28.1, 31.9] swap, 7.0% [6.2, 7.9] traded; extended circuit strict route 4.1% / 0.5%. In traded the event is split between the verb and the seven following words in blocks 5-16.

**Round 3 (results/decomp, decomp_results.py).** 221 final-position heads and MLPs in blocks 11-27 ranked on discovery, patched as top-k and 39 random k-sets on 128 fresh pairs. Traded: top 2 (B17 MLP, B19 H11) 70.5% [68.0, 73.2]; top 16 leave -1.6% [-4.3, 0.9]; random medians need 64 and 221. Swap: B17 MLP alone 62.7% [58.9, 66.7]; top 8 leave 11.1% [7.5, 14.5]. Words after the verb: only B4 H2 at "their" stands out (0.61 of 3.65 logits).

**Compute.** Posted Modal charges $2.72 of $9 (results/modern/billing.json, modern_billing.py); round 3 posted $0.417, plus one CPU compile not yet posted. Downloads: transformers 4.51.3 wheel (44 MB installed) into the session scratch folder on 27 November, for a local CPU smoke test of the remote code with a tiny random model; nothing else over 20 MB.

**Next.** (1) Path-level test of B17 MLP and B19 H11: what they read and what reads them. (2) Search the late blocks that turn the event into a noun choice. (3) Map the six unmapped fresh groups if all 128 pairs are wanted in the maps.
