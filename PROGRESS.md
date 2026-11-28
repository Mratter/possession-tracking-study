# Possession study

**Milestone.** The registered residual-map and path search is complete and scored (event_results.py -> results/event/summary.json). Paper (paper/main.pdf, 7 pages) and explorer.html are updated from it. check.py and the Edge audit (verify_explorer.cjs, 20 items, 8 maps) pass.

**Mechanism result.** Qwen2.5-1.5B, fresh words: the event suffices at the verb in blocks 0-10 (traded) / 0-14 (swap) and at the final token from block 18 / 15; no interior token qualifies in any map. Query donors suffice at the final token from 18, noun-reversal donors only from 23 / 22. Neither frozen route passed: interior paths 1.9% / 4.3%; verb-to-final heads (L15 H1/H2/H4, L16 H5/H7) 5.3% / 47.5% (swap passes every other test). Qwen2.5-0.5B: no clean pairs, transferred routes null. SmolLM2-1.7B: same verb-then-final shape (verb to 11, final from 15 / 12 of 24). Mechanism unresolved.

**Earlier.** No TinyLM save or Pythia final passed; Qwen2.5 first passes at 1.5B, SmolLM2 at 1.7B; the three-head test missed (25.6%). See results/modern/summary.json.

**Compute.** Modal charges on record (check.py): $1.33 posted-or-estimated of $9. This continuation spent about $0.06 by runtime estimate against its $4 cap (two edge runs, one failed 0.5B start, two CPU compiles). Billing for these five apps is not yet reconciled against Modal's report. No download over 20 MB.

**Next.** (1) Multi-position patching in the middle blocks where no single token suffices. (2) More items per template to separate the 47.5% near miss from 50%. (3) Test the block-15/16 heads on the long templates. Python: E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe with two numerical threads; Edge audit needs a headless Edge profile path as argv[2].
