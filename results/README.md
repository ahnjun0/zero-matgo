# Raw results

Numbers behind section 8 of the main README. All matches use paired deals: every deal
is played twice with the seats swapped. Machine: Apple M4, 10 cores, CPU only.

| File | Produced by |
|---|---|
| `baselines.json` | `python experiments/baselines.py --deals 200` |
| `seeds/<run>_metrics.csv` | a training run (one row per iteration; row 0 is the untrained network) |
| `seeds/<run>_vs_*.json` | `evaluate.py` on the final checkpoint of that run |
| `seeds/hist_vs_nohist_s<seed>.json` | `evaluate.py` between the two final checkpoints of one seed |
| `seeds/*_policy_stats.json` | `experiments/policy_stats.py` |

`<run>` is `hist_s0`, `hist_s1`, `hist_s2` for the runs of section 8.3 and `nohist_s0`,
`nohist_s1`, `nohist_s2` for the runs without observation history of section 8.4. The
run `hist_s0` was made first, in a directory called `runs/laptop`, and
`hist_s0_policy_stats.json` still names that path.

## The small training runs

```bash
# section 8.3, SEED = 0, 1, 2
python train.py --preset small --iterations 20 --games-per-iter 128 --simulations 80 \
    --lr 3e-4 --buffer-size 12000 --workers 6 --eval-every 4 --eval-deals 40 --eval-sims 64 \
    --device cpu --seed $SEED --run-dir runs/hist_s$SEED

# section 8.4: the same with --max-seq-len 1
python train.py --preset small --iterations 20 --games-per-iter 128 --simulations 80 \
    --lr 3e-4 --buffer-size 12000 --workers 6 --eval-every 4 --eval-deals 40 --eval-sims 64 \
    --device cpu --seed $SEED --max-seq-len 1 --run-dir runs/nohist_s$SEED
```

Final evaluations, all with 64 simulations per move for the network-guided search and
with the checkpoint of the last iteration (not the one selected by the in-training
evaluation):

```bash
CK=runs/hist_s0/latest.pt
python evaluate.py --a mcts-net --checkpoint $CK --b heuristic --deals 200 --sims 64 --seed 1
python evaluate.py --a mcts-net --checkpoint $CK --b mcts-net  --deals 200 --sims 64 --seed 1   # opponent: untrained network of the same size
python experiments/policy_stats.py --checkpoint $CK --games 600
python experiments/policy_stats.py --like $CK --games 600                                        # untrained network of the same size
python experiments/policy_stats.py --games 600                                                   # untrained network of the default size

# history against no history, one seed
python evaluate.py --a mcts-net --checkpoint runs/hist_s0/latest.pt \
    --b mcts-net --checkpoint-b runs/nohist_s0/latest.pt --deals 200 --sims 64 --seed 1

# seed 0 with history only
python evaluate.py --a mcts-net --checkpoint $CK --b random     --deals 100 --sims 64 --seed 1
python evaluate.py --a mcts-net --checkpoint $CK --b mcts-score --deals 100 --sims 64 --seed 1
```

The untrained networks are stored as `untrained_small_policy_stats.json` (same size,
with history), `untrained_small_nohist_policy_stats.json` (same size, `--max-seq-len 1`)
and `untrained_default_size_policy_stats.json`.

The runs are seeded, but self-play runs in several processes and floating-point results
differ between machines, so a repetition will give similar, not identical, numbers. On
the same machine the evaluations are deterministic. The checkpoints themselves are not
stored in the repository.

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
