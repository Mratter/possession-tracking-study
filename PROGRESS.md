# Possession study | completed 27 November 2026

**Milestone.** The positive controls, size boundary, causal contrast, twenty-item explorer audit, reader tour and compiled five-page draft are complete. Open paper/main.pdf or explorer.html. No jobs need resuming.

**What passed.** None of the 66 TinyLM saves or the screened Pythia finals passed. Pythia-12B solved 39/192 complete pairs. Ten of sixteen modern finals passed the identical test. Qwen2.5 base first passed at 1.5B (169 keeps, 179 trades, 156 complete pairs, each out of 192). The 0.5B base solved 16 pairs. Instruction-tuned Qwen crossed at the same tested size. SmolLM2 base and Instruct both first passed at 1.7B. See summarize_behavior.py, cloud_modern.py, modern_results.py and results/modern/summary.json.

**Mechanism and limits.** Protocol commits 0bf8537 and aa9e453 precede the corresponding modern measurements. In Qwen base 1.5B the selected heads recovered 25.6% of the noun-donor effect. Zeroing them left 166 pairs correct. The event-only patch missed the matched-random 95th percentile. Base 0.5B recovered 22.2% and failed behavior. Neither model met the causal gate. modern_patch.py and results/modern/causal preserve both screens and random controls. release_inventory.py found one distinct published Qwen 1.5B base weight file. Training onset, seed replication and a sufficient update mechanism remain open.

**Compute and bandwidth.** Total Modal charges posted: $0.95505507 of $9, including the earlier $0.29164716. See results/modal-billing.json and results/modern/billing.json. Weights and remote packages stayed on Modal. The sixteen behavioral and two causal files total 5,681,361 bytes on disk. No local download exceeded 20 MB and no large download awaits the owner.

**Verification.** Use E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe with OMP_NUM_THREADS=2, MKL_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1 and RAYON_NUM_THREADS=1. check.py replays the pilot, verifies earlier saves and modern raw margins, and checks the compiled PDF against the recorded source hashes. modern_tables.py and build_explorer.py rebuild the reader artifacts. verify_explorer.cjs checked the text and all 32 choices on every audit item in Edge. typeset.py compiled the draft twice with pdfLaTeX. The course of the earlier work and transfer-wording correction remain in PROTOCOL.md.

**Next three steps.**

1. Read a matched keep/trade pair in the explorer and inspect the expected answer and model choices.
2. Review the paper's behavioral boundary and the failed causal criterion before selecting a venue.
3. If continuing the mechanism question, preregister a search at earlier token positions and confirm it on fresh names and nouns.
