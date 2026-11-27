# Possession study

The TinyLM and Pythia negative branch is complete. Three TinyLM finals averaged 49.22% correct. None of 66 saves passed. Pythia-12B solved 39/192 complete keep/trade pairs. See results/behavior-v2.json, summarize_behavior.py and protocol v2. The earlier Pythia sweep cost $0.29164716 posted. The role-transfer wording correction and its prior measurements remain in PROTOCOL.md and Git.

All sixteen modern finals are measured. Both Qwen2.5 forms first passed at 1.5B. Base 0.5B solved 16/192 pairs and base 1.5B solved 156/192. Both SmolLM2 forms first passed at 1.7B. The behavioral milestone's full check passed. Raw scores are in results/modern/behavior, with script-derived metrics and audit choices under results/modern. The publisher inventory found one distinct Qwen2.5-1.5B base weight file. Its original training trajectory and seed variation remain unknown.

modern_study.py resumes the held-out causal comparison for the two Qwen base finals. modern_results.py checks the raw margins, selections, matched random sets and full-forward controls. All sixteen modern behavioral jobs cost $0.58152325 posted, in addition to the prior Pythia cost. All weights stayed on the remote workers.

Next: verify both causal records, update the explorer and compile the private draft. Use E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe locally. Set OMP_NUM_THREADS=2, MKL_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1 and RAYON_NUM_THREADS=1. No owner download is pending.
