# Raw results

Numbers behind section 8 of the main README. All matches use paired deals: every deal
is played twice with the seats swapped. Machine: Apple M4, 10 cores, CPU only.

| File | Produced by |
|---|---|
| `baselines.json` | `python experiments/baselines.py --deals 200` |
| `laptop_run_metrics.csv` | the training run below (one row per iteration; row 0 is the untrained network) |
| `laptop_run_vs_*.json` | `evaluate.py` on the final checkpoint of that run, see below |
| `laptop_run_policy_stats.json`, `untrained_policy_stats.json` | `experiments/policy_stats.py` |

## The small training run

```bash
python train.py --preset small --iterations 20 --games-per-iter 128 --simulations 80 \
    --lr 3e-4 --buffer-size 12000 --workers 6 --eval-every 4 --eval-deals 40 --eval-sims 64 \
    --device cpu --run-dir runs/laptop
```

Final evaluations, all with 64 simulations per move for the network-guided search and
with the checkpoint of the last iteration (not the one selected by the in-training
evaluation):

```bash
CK=runs/laptop/latest.pt
python evaluate.py --a mcts-net --checkpoint $CK --b heuristic  --deals 200 --sims 64 --seed 1
python evaluate.py --a mcts-net --checkpoint $CK --b mcts-net   --deals 200 --sims 64 --seed 1   # opponent: untrained network
python evaluate.py --a mcts-net --checkpoint $CK --b random     --deals 100 --sims 64 --seed 1
python evaluate.py --a mcts-net --checkpoint $CK --b mcts-score --deals 100 --sims 64 --seed 1
python experiments/policy_stats.py --checkpoint $CK --games 600
python experiments/policy_stats.py --games 600                                                    # untrained network
```

The run is seeded, but self-play runs in several processes and floating-point results
differ between machines, so a repetition will give similar, not identical, numbers.
The checkpoint itself is not stored in the repository.

## What cannot be reproduced from this repository

The table of old checkpoints in section 8.2 was measured on two checkpoints from the
private development history, each loaded with the code of its own commit. Neither the
checkpoints nor that code are published. The ablation in `baselines.json`
(`"group": "sign_ablation"`) reproduces the mechanism with the current code.

## Figures

```bash
pip install matplotlib
python experiments/plot.py
```
