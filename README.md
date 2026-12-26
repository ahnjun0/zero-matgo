# Zero-Matgo

Determinized Monte Carlo tree search and self-play learning for **Matgo**, the
two-player version of the Korean card game Go-Stop. The opponent's hand and the deck
order are hidden, so the search runs over sampled completions of the hidden cards.

Solo project, November 2025 to January 2026. Audited and cleaned up for publication in
December 2026. [한국어 요약](README.ko.md)

## 1. Overview

| | |
|---|---|
| **Rules engine** | Full game with house rules (ppeok, jjok, ttadak, bombs, gukjin conversion, go/stop, bak multipliers), written from scratch. |
| **Environment** | Gymnasium API, 53 discrete actions in three decision phases, 32×48 observation. |
| **Search** | PUCT search over determinized worlds, with leaves batched across games. |
| **Network** | Two-level Transformer (cards within an observation, then observations over time) with phase-specific policy heads and a value head. |
| **Training** | Batched, multi-process self-play with a replay buffer; value target is the payout squashed by tanh. |

**What this repository does and does not show.**

- The search works without learning. With a hand-written leaf evaluator it wins 82.0%
  of 400 games against random play at 100 simulations per move, and 62.7% against a
  rule-based player at 400 simulations ([8.1](#81-search-without-learning)).
- The training runs of 2025-2026 did **not** produce a strong agent. The audit traced
  this to a sign error in the selection step of the search, which made the agent prefer
  moves that were good for its opponent. Two checkpoints from that period play a
  capturing card in 5-6% of the positions where they have the choice; uniform random
  play does so in 57-59% ([8.2](#82-why-the-original-runs-failed)).
- After the fix, a 36-minute CPU run produces a policy that plays the capturing card
  in 91.5% of those positions. Guiding the search, it wins 64.2% of 400 games against
  the rule-based player ([8.3](#83-a-small-run-after-the-fix)). This is a sanity check
  of the pipeline, not a result about playing strength. No large trained model is
  released or claimed.

All changes made during the audit are listed in [docs/CHANGES.md](docs/CHANGES.md),
split into bug fixes, additions and refactoring.

## 2. Problem formulation

Matgo is played with 48 hwatu cards, four for each of twelve months. Each player gets
10 cards, 8 lie face up on the floor and 20 form the deck. On a turn the player plays
one hand card, which captures a floor card of the same month if there is one, then
flips the top deck card, which captures in the same way. Captured cards score as sets.
A player who reaches 7 points chooses between **stop**, which ends the game and pays
the score times several multipliers, and **go**, which continues for a higher payout
at the risk that the opponent wins first and is paid double.

As a learning problem it differs from the board games AlphaZero was built for:

| Property | Consequence |
|---|---|
| **Hidden information.** The player sees neither the opponent's 10 cards nor the order of the deck. | There is no single state to search from. The search must reason over the set of states consistent with what the player has seen. |
| **Chance.** Every turn flips an unknown card. | The same action sequence leads to different states. |
| **Graded payoff.** The payout ranges from 7 to several hundred points through multipliers (20,000 random games: median 15, 99th percentile 88, maximum 608). | A win/loss signal ignores what go/stop is about. The value target has to carry magnitude. |
| **Three kinds of decisions.** Play a card, choose between two floor cards, go or stop. | The action sets differ in size and meaning, so one flat policy head fits poorly. |

## 3. What was built

1. A rules engine with one implementation of the transition logic, used by the
   environment, the search and the tests.
2. A determinized PUCT search that shares one tree across sampled worlds and evaluates
   the leaves of many games in one network batch.
3. A policy/value network that treats cards as tokens, adds a second Transformer over
   the player's past observations, and routes each decision phase to its own head.
4. A self-play training loop with paired-deal evaluation.
5. An audit of all of the above, which found the reason the original runs failed
   and fixed it, with regression tests and an ablation.

```mermaid
flowchart LR
    subgraph core["core/ : rules, no ML"]
        engine["MatgoEngine<br/>legal_actions, process_action"]
        rules["MatgoRules<br/>scores and multipliers"]
        state["GameState<br/>full state, cheap clone"]
        encoder["ObservationEncoder<br/>one player's view, 32x48"]
    end
    subgraph envs["envs/"]
        env["MatgoEnv (Gymnasium)<br/>deal, step, action mask"]
    end
    subgraph agents["agents/"]
        search["MCTSSearcher<br/>determinized PUCT, batched"]
        evals["Evaluators<br/>network, score difference, uniform"]
        net["MatgoNet<br/>two-level Transformer"]
        selfplay["selfplay<br/>batched games to trajectories"]
        arena["arena<br/>paired-deal matches"]
        players["Players<br/>random, rule-based, MCTS, human"]
    end
    scripts["train.py, play.py, evaluate.py"]
    engine --> rules
    engine --> state
    env --> engine
    env --> encoder
    search --> engine
    search --> evals
    evals --> net
    evals --> encoder
    selfplay --> search
    players --> search
    arena --> players
    scripts --> selfplay
    scripts --> arena
```

## 4. Game environment and house rules

Rules vary between tables. The engine implements the following set.

| Rule | Implementation |
|---|---|
| Deal | 10 cards each, 8 on the floor, 20 in the deck. No bonus cards. |
| Go/stop | Offered at 7 points, and again after a go only when the score has risen. |
| Scoring | Brights: 3 cards 3 points (2 with the rain bright), 4 cards 4, 5 cards 15. Ribbons: 5 cards 1 point, +1 each; three of a kind +3. Animals: **7 cards 1 point**, +1 each; three birds (godori) +5. Junk: 10 cards 1 point, +1 each; double junk counts twice. |
| Go bonus | +1 for the first go, +2 in total from the second, then doubled for each go from the third. |
| Bak (doubling) | Gwang-bak: winner has 3+ brights, loser none. Pi-bak: winner has 10+ junk, loser 7 or fewer. Mung-bak: winner has 7+ animals. Go-bak: the loser had called go. |
| Ppeok | Hand card and flip match the same floor card: all three stay as a stack. Capturing the stack takes one junk from the opponent, two if the capturer made the stack. Three ppeoks by one player win outright for 7 points. |
| Jjok, ttadak, sweep | Each takes one junk from the opponent. |
| Bomb | Three of a month in hand and the fourth on the floor: all four are captured, one junk is taken, the payout doubles, and the player receives two pass tickets. Two in hand and two on the floor are also taken together (one ticket, no doubling). |
| Gukjin | The September animal may count as a double junk. The engine converts it when that brings the score to 7, when it raises the payout at a stop, or when it saves the loser from pi-bak. |
| Draw (nagari) | Both hands empty without a stop, or a go with no cards left to play. |

Simplifications, compared with the game as people play it:

- A bomb is played automatically when its condition holds. Declaring a shake (three of
  a month in hand, none on the floor) is not implemented, so the shake multiplier only
  comes from bombs.
- When the flipped card matches two floor cards, the engine takes the one that reached
  the floor first. Only hand cards get a choice.
- A deal with four cards of one month (chongtong) would end the game before the first
  move. The engine detects it, and the environment deals again.
- Animals score from seven cards. Most rule sets score them from five; this follows the
  original implementation.

**Actions** (`Discrete(53)`): 0-47 play the card with that id, 48-49 take the lower or
higher id of two matching floor cards, 50 go, 51 stop, 52 spend a pass ticket.

**Observation** (`32 x 48`, one column per card): where the card is (my hand, floor, my
captures, opponent's captures), six scalars broadcast to all cards (both scores, go
counts and gukjin states), the two floor-selection candidates, a phase one-hot, and the
card's month and type. The month and type features are the only game knowledge given
to the network; the scoring rules are not.

## 5. Determinized MCTS

```mermaid
flowchart TD
    root["Root: what the player to move knows<br/>own hand, floor, both capture piles, card counts"]
    det["Determinize: shuffle the unseen cards and deal them<br/>to the opponent's hand and the deck"]
    sel["Select: follow argmax Q + U through the shared tree,<br/>among the actions legal in this world"]
    term{"Game over?"}
    tv["Terminal value<br/>tanh(payout / 20) with sign, 0 for a draw"]
    ev["Evaluate the leaf<br/>one batch across all games being searched"]
    exp["Expand: one child per legal action, prior from the policy"]
    back["Back up along the path,<br/>negating the value when the player changes"]
    out["After N simulations: root visit counts<br/>give the move and the policy target"]
    root --> det --> sel --> term
    term -- yes --> tv --> back
    term -- no --> ev --> exp --> back
    back -- "next simulation, new world" --> det
    back --> out
```

**What is sampled.** The searching player knows its own hand, the floor, both capture
piles, the card waiting for a floor selection, and how many cards and pass tickets the
opponent holds. All other cards are shuffled uniformly and dealt to the opponent's hand
and the deck (`agents/mcts/search.py::determinize`). A new world is sampled for every
simulation. `tests/test_mcts.py` checks that a sampled world keeps everything the
player knows, contains each card exactly once and leaves the real state untouched.

**The tree.** One tree is shared by all sampled worlds, and a node is identified by the
actions that lead to it. Statistics at a node therefore average over worlds, which is
what makes the root visit counts an estimate over the player's uncertainty. Selection
uses PUCT, `Q + c * P * sqrt(N_parent) / (1 + N)`, over the actions that are legal in
the current world.

**Value signs.** Each node stores its value for the player to move in it, and the
backup negates the value whenever the player changes between a node and its parent.
The player does not always change: after a card that needs a floor selection, or that
reaches 7 points, the same player decides again. Selection reads a child's value from
the point of view of the player who is choosing. The original code omitted that last
conversion ([8.2](#82-why-the-original-runs-failed)).

**No information leak.** The network input is built from one player's view only.
`tests/test_encoder.py` reshuffles the opponent's hand and the deck and checks that the
observation does not change.

**Final move.** Self-play samples in proportion to the root visit counts for the whole
game, with Dirichlet noise on the root prior. Evaluation plays the most visited move.

## 6. Network architecture

```mermaid
flowchart TD
    input["Observation sequence (B, T, 32, 48)<br/>the player's own earlier observations and the current one"]
    l1["Level 1: card Transformer, 6 layers<br/>48 card tokens per observation"]
    pool["Mean over cards: one vector per observation"]
    l2["Level 2: temporal Transformer, 3 layers<br/>over the T vectors, padding masked"]
    last["Card tokens of the current observation"]
    fuse["Fusion: concatenate context to each card token,<br/>MLP, residual, LayerNorm"]
    play["Play head: one logit per card (0-47),<br/>pooled logit for pass (52)"]
    sel["Select head: scores of the two<br/>candidate floor cards (48-49)"]
    gs["Go/stop head: pooled, 2 logits (50-51)"]
    val["Value head: pooled, tanh"]
    mask["Legal-action mask read from the observation"]
    input --> l1 --> pool --> l2 --> fuse
    l1 --> last --> fuse
    fuse --> play --> mask
    fuse --> sel --> mask
    fuse --> gs --> mask
    fuse --> val
```

- **Level 1, cards.** Each of the 48 cards is a token with 32 features and a learned
  embedding of its id. Self-attention between cards can relate a hand card to the floor
  cards of its month and to partly completed sets.
- **Level 2, time.** The card tokens of each observation are averaged into one vector,
  and a second Transformer runs over the vectors of the player's observations so far.
  Its output at the current step is concatenated to every card token of the current
  observation. The intent is to let the network use what the sequence of public events
  says about the cards it cannot see. Whether it does has not been measured, see
  [Limitations](#9-limitations).
- **Phase-specific heads.** Playing a card is scored per card token, so the logit of a
  card comes from that card's own representation. A floor selection scores the two
  candidate cards with a shared scorer. Go/stop and pass use pooled features. The phase
  is read from the observation, and a batch may mix phases.
- **Masking.** Logits of actions outside the current phase, and of cards not in the
  hand, are set to -1e4. Training and inference use the same forward pass and mask.
- **Value.** One scalar in [-1, 1] for the player to move, trained toward
  `tanh(payout / 20)` with a positive sign for the winner, negative for the loser, 0 for
  a draw. A 7-point win maps to 0.34 and a 40-point win to 0.96.

Default size: d_model 256, 4 heads, 7.6M parameters.

**Where history is used.** In the search only the root evaluation receives the player's
history. Inside a sampled world the search has no observation history for the opponent,
so leaves are evaluated from their current observation alone. Half of the training
samples drop their history so that the network is trained on both kinds of input
(added during the audit, see [docs/CHANGES.md](docs/CHANGES.md)).

## 7. Self-play and training pipeline

```mermaid
flowchart LR
    sp["Batched self-play<br/>all unfinished games searched together"]
    traj["One trajectory per player and game:<br/>observations, visit distributions, outcome"]
    buf["Replay buffer<br/>most recent samples"]
    train["Train<br/>CE(visits, policy) + 3 * MSE(outcome, value)"]
    ckpt["Checkpoint"]
    evalm["Evaluate against a fixed baseline<br/>on paired deals"]
    sp --> traj --> buf --> train --> ckpt --> sp
    ckpt --> evalm
```

- **Batching.** In every search round each unfinished game advances by one simulation,
  and the leaves of all games go to the network as one batch. With several worker
  processes, each worker runs its own batch of games.
- **Samples.** One per decision. The input is the deciding player's observations up to
  that decision, the policy target is the root visit distribution, the value target is
  the outcome of the game for that player.
- **Loss.** Cross-entropy to the visit distribution plus MSE to the outcome, weighted
  1 : 3. Adam with weight decay 1e-4 and cosine learning-rate restarts.
- **Devices.** CUDA, Apple MPS and CPU, selected with `--device`. Mixed precision is
  used for inference on CUDA only. During the audit the code was run on CPU and MPS;
  the CUDA path was not re-run.

| | Original runs (2025-2026, rented GPU) | Small run in 8.3 (laptop CPU) |
|---|---|---|
| Model | d_model 256, 6 + 3 layers, 7.6M parameters | d_model 128, 3 + 2 layers, 1.1M parameters |
| Self-play | 200 iterations × 500 games, 1,600 simulations per move, 16 workers | 20 iterations × 128 games, 80 simulations per move, 6 workers |
| Optimization | batch 512, 3 epochs, lr 1e-4, buffer 50,000 samples | batch 128, 2 epochs, lr 3e-4, buffer 12,000 samples |
| Search | c_puct 1.0, Dirichlet α 0.15, ε 0.15 | same |

The left column is the configuration in the last version of the original `train.py`
and is available as `--preset full`. It has not been run with the corrected code.

## 8. Experiments and results

All matches use **paired deals**: every deal is played twice with the seats swapped, on
the same shuffle. Matgo has a large luck component and this removes most of the
variance that comes from the cards. Results give wins, losses and draws, the win rate
with a 95% Wilson interval, and the **mean payout margin** (points won minus points
lost, per game). The two measures can disagree, because the size of a win varies by an
order of magnitude.

Opponents: **random** plays uniformly among legal moves. **Rule-based** captures
whenever it can, values cards by type and by how close they bring either side to a
set, and calls go unless it is well ahead or the opponent is close to 7 points.

### 8.1 Search without learning

The search-only agent uses a uniform prior and a hand-written leaf value, the tanh of
the public score difference plus a small term for the difference in captured cards. The
two weights were set by hand and not tuned. This isolates the search from the network.

| Agent | Opponent | W / L / D | Win rate (95% CI) | Mean payout margin |
|---|---|---|---|---|
| Random | Random | 171 / 173 / 56 | 42.8% (38.0-47.6) | +0.17 |
| Rule-based | Random | 239 / 93 / 68 | 59.8% (54.9-64.4) | +22.65 |
| Search-only, 100 sims | Random | 328 / 64 / 8 | 82.0% (77.9-85.5) | +19.86 |
| Search-only, 100 sims | Rule-based | 229 / 144 / 27 | 57.2% (52.4-62.0) | -1.68 |
| Search-only, 400 sims | Rule-based | 251 / 117 / 32 | 62.7% (57.9-67.3) | +3.65 |

![Search-only agent against the rule-based player for 10 to 400 simulations per move](docs/figures/search_scaling.svg)

Strength grows with the simulation budget and flattens between 200 and 400 simulations.
At 100 simulations the search wins more games than the rule-based player but fewer
points: the rule-based player calls go aggressively, loses more often and wins larger
payouts when it does win.

Reproduce: `python experiments/baselines.py --deals 200` (a few minutes on a laptop). Raw results: [results/baselines.json](results/baselines.json).

### 8.2 Why the original runs failed

Self-play training in December 2025 and January 2026 did not produce an agent that
played sensibly. The symptom was noticed at the time: an analysis script committed on
2025-12-13 is built around the question "why does the model not play cards that match
the floor?" In the weeks that followed the observation gained month and type features,
the policy head became per-card, the loss weights were varied and the temporal
Transformer was added (section 8.4). None of these could remove the cause.

The audit found the cause in the search. Each node stored its value for the player to
move in that node, and selection maximized that stored value directly. After an
ordinary move the child node belongs to the opponent, so the search selected the moves
that were best for the opponent. The error entered on 2025-11-30, when backpropagation
was rewritten and selection was not, one day after the network was first connected. It
stayed in the code until the end of the project, so all training runs from that date on
used it.

**Ablation.** The same search and evaluator with the original selection rule
(`experiments/baselines.py`, 400 games each, 100 simulations):

| Selection rule | vs. random | vs. rule-based |
|---|---|---|
| Corrected | 82.0% won, margin +19.86 | 57.2% won, margin -1.68 |
| Original | 34.0% won, margin -7.08 | 20.8% won, margin -36.06 |

![Win rate of the same search with the corrected and with the original selection rule](docs/figures/sign_ablation.svg)

For reference, random play against itself wins 42.8% of games (the rest are losses
and draws). The original rule is worse than not searching at all.

**What the old checkpoints learned.** Two checkpoints from the private history were
loaded with the code of their own commits and played without search, taking the most
probable legal move of the policy head:

| Checkpoint | Parameters | Plays a capturing card when it can choose | Win rate vs. random (600 games) |
|---|---|---|---|
| 2025-12-14 | 1.3M | 5.1% (uniform random: 59.0%) | 24.7% |
| 2026-01-07 | 5.1M | 6.3% (uniform random: 56.5%) | 21.5% |
| Random play, for reference | | | 42.0% |

The games in this table were played with the engine of the respective commit, which
still had the two rule errors listed in [docs/CHANGES.md](docs/CHANGES.md).

"Can choose" means the hand holds at least one card that matches the floor and one
that does not (about 3,800 decisions per checkpoint). Both policies avoid captures
almost completely. This is what a network trained to imitate a search with inverted
preferences should learn. The checkpoints and the old code are not published, so this
table cannot be reproduced from this repository; the ablation above can.

Three further errors affected the same runs and are fixed here: the temporal input
contained the opponent's observations and with them the opponent's hand, sampled worlds
could contain a known card twice, and two capture rules were wrong in the engine. See
[docs/CHANGES.md](docs/CHANGES.md).

### 8.3 A small run after the fix

To check that the corrected pipeline learns, a small model (1.1M parameters) was
trained on a laptop CPU (Apple M4, 6 self-play workers) for 20 iterations of 128 games:
2,560 games at 80 simulations per move, 36 minutes in total.

**During training.** Every four iterations the network-guided search (64 simulations,
greedy) played the rule-based player on the same 40 paired deals.

![Losses and evaluation results over the 20 iterations of the small run](docs/figures/training_curve.svg)

| Iteration | Self-play games so far | W / L / D | Win rate | Mean payout margin |
|---|---|---|---|---|
| 0 (untrained) | 0 | 40 / 36 / 4 | 50.0% | -15.66 |
| 4 | 512 | 48 / 26 / 6 | 60.0% | +1.11 |
| 8 | 1,024 | 48 / 27 / 5 | 60.0% | -3.31 |
| 12 | 1,536 | 47 / 30 / 3 | 58.8% | -2.11 |
| 16 | 2,048 | 54 / 23 / 3 | 67.5% | +3.20 |
| 20 | 2,560 | 48 / 23 / 9 | 60.0% | -2.11 |

The policy loss fell from 1.66 to 1.44 and the value loss from 0.35 to 0.21. With 80
games per point the interval is about ±11 points wide, so the differences between the
later iterations are within noise. What the curve supports is the step from the
untrained network to the trained ones, most clearly in the payout margin.

**After training.** The checkpoint of the last iteration, 64 simulations per move:

| Opponent | W / L / D | Win rate (95% CI) | Mean payout margin |
|---|---|---|---|
| The same search with an untrained network | 282 / 118 / 0 | 70.5% (65.9-74.8) | +9.59 |
| Search with the hand-written evaluator, 64 sims | 127 / 73 / 0 | 63.5% (56.6-69.9) | +3.21 |
| Rule-based | 257 / 121 / 22 | 64.2% (59.4-68.8) | +0.79 |
| Random | 154 / 39 / 7 | 77.0% (70.7-82.3) | +11.05 |

**The policy head alone.** The same measurement as in 8.2, without search:

| Network | Plays a capturing card when it can choose | Win rate vs. random, policy only (600 games) |
|---|---|---|
| Checkpoints of 2025-2026 (from 8.2) | 5.1%, 6.3% | 24.7%, 21.5% |
| Untrained | 50.9% | 62.0% |
| After the small run | 91.5% | 81.5% |

The untrained network already wins 62% without search. This initialization happens to
choose stop at every go/stop decision, and never calling go is an advantage against an
opponent that calls it at random: a player that moves randomly but always stops wins
60.0% of 2,000 games against uniform random play.

Read this as evidence that the loop is wired correctly and nothing more. The run uses
about a thousandth of the simulations of the configuration it was scaled down from, it
is a single seed, and the opponents are weak. Commands and raw numbers are in
[results/README.md](results/README.md).

### 8.4 Development history

Dates are from the private commit history.

| Date | Step |
|---|---|
| 2025-11-26 | Rules engine, Gymnasium environment, determinized MCTS with rollouts. |
| 2025-11-29 | Policy/value network connected to the search; self-play training loop. |
| 2025-11-30 | Backpropagation rewritten for network values. The selection sign error enters here. |
| 2025-12-03 to 12-12 | Network changed several times (dense residual, 1-D convolution, Set Transformer), ending with a Transformer over card tokens. |
| 2025-12-13 | Phase channels in the observation and phase-specific policy heads. |
| 2025-12-14 | Month and type features added to the observation. Per-card policy head. |
| 2025-12-15 | Loss weights and search hyperparameters varied. |
| 2026-01-06 | Pass action, candidate-scoring head for floor selection. |
| 2026-01-07 to 01-08 | Temporal Transformer added as a second level. |
| 2026-12 | Audit, fixes and this repository. |

## 9. Limitations

**Results**

- There is no strong trained agent. The only training run with the corrected code is
  the small one in 8.3.
- The baselines are weak. There is no comparison with human players or with existing
  Go-Stop programs.
- The two-level design has no ablation. Whether the temporal level helps is not known.

**Search**

- Determinization assumes each sampled world is fully observed by both players. The
  search can therefore pick different best moves in different worlds and average them
  (strategy fusion), and it never values a move for the information it hides or
  reveals. This is a known weakness of the approach
  ([Frank and Basin, 1998](#14-references); [Long et al., 2010](#14-references)).
- Worlds are sampled uniformly. What the opponent's earlier moves say about its hand
  is ignored, for example that it did not capture a card it could have.
- Nodes are keyed by action sequence, and there are no chance nodes. Different deck
  flips and different opponent hands share one node, and a node's children are created
  from the world that first expanded it. An opponent node can lack moves that are legal
  in a later world; they are only added when none of the existing children is legal.
  Information set MCTS ([Cowling et al., 2012](#14-references)) handles this properly
  with availability counts.
- Leaves are evaluated without history (section 6).

**Observation**

- Not encoded: pass tickets held by either player, the shake/bomb multiplier, ppeok
  counts, the opponent's hand size and the number of cards left in the deck.

**Game model**

- The simplifications listed in section 4.
- `tanh(payout / 20)` saturates above about 40 points, so the agent has little
  incentive to distinguish a large win from a very large one.

**Engineering**

- The engine is plain Python. On an Apple M4, six worker processes play 128 games at
  80 simulations per move in about 20 seconds with the small model.

## 10. Installation and quick start

Python 3.10 or newer (tested on 3.12, 3.11 and 3.10). No trained weights are needed for any command below.

```bash
git clone https://github.com/ahnjun0/zero-matgo.git
cd zero-matgo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Watch two agents play, or play yourself:

```bash
python play.py --p0 mcts-score --p1 heuristic --games 10
python play.py --p0 human --p1 mcts-score
python play.py --p0 mcts-score --p1 random --games 1 --verbose
```

Compare two agents on paired deals:

```bash
python evaluate.py --a mcts-score --b heuristic --deals 100 --sims 100
```

Run the training loop:

```bash
python train.py --preset smoke     # a few seconds: self-play, training, evaluation, checkpoint
python train.py --preset small --workers 6
python evaluate.py --a mcts-net --checkpoint runs/small/best.pt --b heuristic --deals 100
```

Agents: `random`, `random-stop`, `heuristic` (rule-based), `mcts-score` (search with the
hand-written evaluator), `mcts-net` (search with the network), `human`. Without
`--checkpoint`, `mcts-net` uses a **randomly initialized** network and says so. That
mode exists to exercise the code path; its results are not a measure of training.

`python train.py --help` lists every hyperparameter. `--preset full` is the
configuration of the original GPU runs.

## 11. Running tests

```bash
pytest
```

437 tests, about ten seconds. They cover

- scoring, multipliers and each special rule (`tests/test_rules*.py`, `tests/test_engine.py`),
- invariants on 300 seeded random games: every card in exactly one place, no dead cards
  on the floor, balanced hands, termination, consistent rewards,
- the observation contains no hidden information (`tests/test_encoder.py`),
- determinization, value signs, and a search-level regression test for the selection
  error (`tests/test_mcts.py`),
- network shapes, phase routing in mixed batches, invariance to padding, checkpoints
  (`tests/test_model.py`, `tests/test_phase_multihead.py`),
- self-play targets, the absence of the opponent's hand from training inputs, and the
  training loop end to end (`tests/test_selfplay_and_training.py`),
- paired deals and the command-line tools (`tests/test_arena_and_cli.py`).

## 12. Repository structure

```text
core/           rules engine: cards, state, transitions, scoring, observation encoder
envs/           Gymnasium environment
agents/
  mcts/         tree node and determinized search
  networks/     two-level Transformer, checkpoints
  evaluators.py network, score-difference and uniform leaf evaluators
  player.py     random, rule-based, MCTS and human players
  selfplay.py   batched self-play
  arena.py      paired-deal matches and statistics
  factory.py    builds players from command-line names
train.py        self-play training loop
play.py         play or watch games
evaluate.py     compare two agents
experiments/    scripts behind section 8
results/        raw numbers behind section 8
docs/           figures and the list of changes
tests/
LICENSE         MIT
```

## 13. License

MIT, see [LICENSE](LICENSE).

## 14. References

- D. Silver et al. *A general reinforcement learning algorithm that masters chess,
  shogi, and Go through self-play.* Science 362, 2018.
- P. I. Cowling, E. J. Powley, D. Whitehouse. *Information Set Monte Carlo Tree Search.*
  IEEE Transactions on Computational Intelligence and AI in Games 4(2), 2012.
- I. Frank, D. Basin. *Search in games with incomplete information: a case study using
  Bridge card play.* Artificial Intelligence 100, 1998.
- J. R. Long, N. R. Sturtevant, M. Buro, T. Furtak. *Understanding the success of
  perfect information Monte Carlo sampling in game tree search.* AAAI, 2010.
- M. L. Ginsberg. *GIB: Imperfect information in a computationally challenging game.*
  Journal of Artificial Intelligence Research 14, 2001.
- A. Vaswani et al. *Attention is all you need.* NeurIPS, 2017.
