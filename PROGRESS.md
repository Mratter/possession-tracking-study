# Study status, 27 November 2026

M0 and M1 are complete. M2 is running locally. Seed 1701 reached a verified save at step 4608 of 12288, with 37,748,736 targets and validation loss 1.79058 nats/token. Seeds 1702 and 1703 follow in the same process. See the training snapshot in results/check.json and the live history in runs/1701/history.json. The general-text comparison added to the brief is complete at final checkpoints.

## Findings

- On the owner's final TinyStories model, 194/384 object choices were correct. It kept the same preferred noun after a change of ownership on 176/192 pairs and solved both versions on 9/192. The two candidates received 80.32% of the next-token probability on average. All four simple copy controls passed. See assay.py, results/pilot.json and check.py.
- In 110,558 packed training stories, 31,737 mentioned both a parent word and a child word. The explicit toy-holding pattern matched 15 child and 2 parent subjects. Giving verbs followed parent and child words 14.67 and 1.31 times per 1,000 mentions respectively. These counts miss names and pronouns, and giving includes acts such as giving a hug. The data do not establish that most stories centre on both roles. See corpus_habits.py and results/corpus-habits.json.
- The pilot preferred the correct object on 96/192 family items when the child held the toy and 97/192 when the parent held it. On the corrected role-answer items it identified the recipient on 14/16 parent-to-child transfers and 3/16 child-to-parent transfers. A lexical preference for the answer "child" could produce this asymmetry. See family.py, assay.py and results/pilot-family.json.
- Three public Pythia-14M final seeds scored 50.00%, 50.78% and 50.00% on held-out neutral-role prompts, sample SD 0.45 percentage points. Both members of a pair were correct on 0, 9 and 0 of 192 pairs. The donor contrasts were 0.00164, 0.02520 and 0.00093 logits. All fall below the registered 0.10 minimum for a recovery ratio. No pair's selected-component profile correlation cleared its matched random 95th percentile. The data do not establish a common possession mechanism. See pythia.py, intervene.py, compare.py and results/pythia-comparison.json. The public-model comparison changes architecture, tokenizer and training budget along with corpus.

## Decisions and corrections

The protocol at 7f697fb precedes all project model runs. The owner checkpoint is seed 407 from the story run, not the nearby books experiment. The owner added corpus-role controls and the general-text comparison after the original pilot had been scored and around launch of the first local seed. The dated amendment records what was known. The story tokenizer splits the answer " father", so the transfer prompts use " mom" and " dad".

An initial generator introduced the parent first regardless of name order. It produced 32 distinct prompts across 64 transfer rows. Commit 762acb3 preserves the first evaluations. Commit 96b1dee corrects mention order. Every affected pilot and public-model split was rerun, and check.py verifies uniqueness. The transfer wording correction was made after seeing those initial scores.

All Pythia files came from EleutherAI's pinned public revisions. A TLS failure interrupted retrieval of seed 3's tokenizer. Its Git blob ID matched seed 1's downloaded tokenizer; we reused that verified file. results/pythia-sources.json records the publisher metadata so cached reruns can proceed offline. The cached-token optimization for Pythia changed some candidate margins at the third decimal place; its interventions use full fp32 forwards throughout. TinyLM's cached readout is checked against a full forward. Replacing every final-position component with its donor value recovers the donor margin.

## Running and resuming

On this machine use PowerShell in the repository and set the interpreter once.

~~~powershell
$studyPython = 'E:/Alireza/sol-gpu-runtime/questions/Scripts/python.exe'
$env:RAYON_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
Get-Content runs/train.stdout.log -Tail 4
Get-Content runs/analysis.stderr.log -Tail 4
~~~

The training launcher began at 14:16 Toronto time (PID 33564). It owns runs/training.lock and saves weights plus a replaceable resume.pt per seed. A one-time local process (PID 9032, started 14:34) waits for the trainer to exit. On successful training of all seeds it calls development.py on two CPU threads, then check.py. Check both logs before starting another process. There is no scheduled or recurring task. Raw trajectory files and the cross-seed TinyLM comparison will appear under results/. Commit these outputs after checking them.

If the training process has exited early, run the first command below. After all three results/train-*.json files exist, the second command resumes missing interventions and behavior scores from the saved weights. The third command independently replays the pilot, checks the fixed prompt controls, checks CPU training resumption, and recomputes the available aggregates and intervention effects from raw records.

~~~powershell
& $studyPython -B -u run_seeds.py
& $studyPython -B -u development.py --device cpu
& $studyPython -B check.py
~~~

The project reuses the owner's installed training environment. No new dependencies were installed. Source arrays and the pilot checkpoint stay read-only in E:/TinyLM. This project's snapshots are local under runs/. Modal spend is $0.00 with zero project ledger rows.

## Next three steps

1. Finish the three training runs, verify all 22 snapshot hashes per seed and commit the training records.
2. Verify held-out interventions and checkpoint trajectories, including null results and undefined ratios. The new TinyLM mechanism, its onset and across-seed similarity are still unmeasured.
3. Build and browser-check the static explorer from the completed results. Then write the venue-checked LaTeX draft and the owner tour.
