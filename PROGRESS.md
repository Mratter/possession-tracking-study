# Possession study

**Milestone.** Two registered mechanism rounds on Qwen2.5-1.5B are complete and in the paper (paper/main.pdf, 8 pages) and explorer.html. check.py and the Edge audit pass. Mechanism: located, not resolved; no tested circuit meets the criterion.

**Round 1 (results/event, event_results.py).** 8-pair maps: event at the verb early, at the final token from block 15-18, never at a single token in between; same shape in SmolLM2-1.7B and in the failing 0.5B. Verb-to-final heads L15 H1/H2/H4, L16 H5/H7 recovered 47.5% (swap) and 5.3% (traded) on 8 fresh pairs.

**Round 2 (results/power, power_results.py -> summary.json).** 128 fresh pairs per template for circuits, 80 for maps (10 of 16 groups finished in budget). Same circuit: 30.0% [28.1, 31.9] swap, 7.0% [6.2, 7.9] traded. In traded the event is split between the verb (34-50%) and the seven following words (50-58%) in blocks 5-16; final position takes over at block 17; query sensitivity from 18, noun from 23. Eight added all-context heads: strict-route recovery 4.1% / 0.5%; clamping the 16 units leaves 1.4% / 1.6% (removal above random in traded, marginal in swap). Union of 24 units, activation patch on long templates: 93-108% recovery (weak evidence).

**Compute.** Posted Modal charges: $2.30 of $9 (results/modern/billing.json, modern_billing.py). Round 1 posted $0.036; round 2 posted $1.449 (estimate $1.92 of its $2 cap), plus two CPU compiles not yet posted. No download over 20 MB to the project; transformers 4.51.3 (44 MB) went to a temporary scratch folder for a local CPU smoke test.

**Next.** (1) Search late final-position components (blocks 22-27) that convert the event into a noun choice. (2) Screen components at the words after the verb in the traded template. (3) Finish the six unmapped fresh groups if the owner wants all 128 pairs in the maps.
