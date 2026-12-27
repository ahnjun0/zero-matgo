# Changes relative to the original research code

The project was developed in a private repository from November 2025 to January 2026.
Before publication, in December 2026, the code was audited end to end. This file lists
what changed, separated into three kinds so that a correction is not mistaken for a
change of method.

The method itself is unchanged: determinized PUCT search, a two-level Transformer with
phase-specific policy heads, self-play with visit-count policy targets and a
`tanh(payout / 20)` value target, and the same loss and optimizer.

Every bug below has a regression test. The numbers in the README were produced with the
code in this repository, not with the original code, unless stated otherwise.

## 1. Bug fixes

### Search

| # | Bug | Effect | Fix | Test |
|---|---|---|---|---|
| S1 | **Selection used the child's value from the child's own point of view.** Backpropagation stored each node's value for the player to move *in that node*, and selection maximized `child.Q + U` directly. After a normal move the child belongs to the opponent, so the search preferred the moves that were best for the opponent. Introduced on 2025-11-30 when backpropagation was rewritten; selection was not updated with it. | Present in all training runs from 2025-11-30 on. Checkpoints from that period play to lose (README, section 8.2). | `MCTSNode.q_for(mover)` converts the value to the point of view of the player who is choosing. | `test_selection_maximizes_the_value_of_the_player_to_move`, `test_search_prefers_the_scoring_capture`, `test_search_with_inverted_q_fails_the_capture_test` |
| S2 | **Leaf values could be backed up with the wrong sign.** A node is keyed by its action sequence, and which player moves next after a card is played depends on the hidden deck flip (reaching 7 points keeps the turn for a go/stop decision). The node kept the player from the first world that reached it, but the network value was always taken for the player to move in the current world. | Wrong sign for a share of the simulations, concentrated at the moves that reach 7 points. | The leaf value is converted to the node's own point of view before the backup, and selection uses the player who actually moves in the current world. | `test_backpropagation_flips_sign_between_players` |
| S3 | **Determinization dealt a second copy of a known card.** While a player chooses between two floor cards, the card just played is in neither the hand nor the floor. It was treated as unseen and could be dealt to the opponent or the deck. | Worlds with 49 cards whenever the root was a floor selection. | The pending card is counted as known. | `test_determinization_never_duplicates_the_pending_card` |
| S4 | **Determinization replaced the opponent's pass tickets with real cards.** | After an opponent's bomb, sampled worlds had too many cards in the opponent's hand and too few in the deck. | Pass tickets are public and are kept. | `test_determinization_keeps_opponent_pass_tickets` |

### Training data and network input

| # | Bug | Effect | Fix | Test |
|---|---|---|---|---|
| T1 | **The temporal input leaked the opponent's hand.** Each training sequence was built from the observations of *every* step of the game, and observations are encoded for whoever is to move. Every second frame was therefore the opponent's view, including the opponent's hand. | The network was trained on information it cannot have at play time. Affects the runs after the temporal level was added (2026-01-07). | A sequence contains only the observations of the player who is deciding. | `test_a_player_only_ever_sees_its_own_hand` |
| T2 | **Training and play used different inputs.** Self-play search evaluated the root without history. Head-to-head play passed history but appended the current frame twice. Training used full sequences with both players' frames. | The temporal level saw three different input distributions. | One convention everywhere: the player's own earlier observations plus the current one. Used by self-play, evaluation and training. | `test_evaluator_uses_history_and_truncates_it`, `test_network_selfplay_runs_with_history` |
| T3 | **Pass tickets marked card 47 as "in my hand".** Tickets have id -1, and the encoder indexed the observation with it. | After a bomb the observation showed a card the player did not hold, and the hand mask allowed it. | Tickets are skipped when the hand channel is written. | `test_pass_ticket_does_not_mark_a_card` |
| T4 | **The loss normalized over actions of other phases.** Inference masked the logits to the current phase. The training path (`forward_all_heads`) took the softmax over all 53 logits. | The policy was trained under a different normalization than it was used with. | One `forward` for training and inference, with a per-sample legal-action mask, so batches may mix phases. | `test_mixed_phase_batch_matches_single_phase_batches`, `test_loss_ignores_masked_actions_and_decreases_when_fitting` |

### Rules engine

| # | Bug | Effect | Fix | Test |
|---|---|---|---|---|
| E1 | **Ttadak was handled as a ppeok.** With two cards of a month on the floor, playing the third and flipping the fourth left all four on the floor, where nothing could capture them, and counted a ppeok for the player. | 625 of 19,422 random games (3.2%). | All four cards are captured and one junk card is taken from the opponent. | `test_ttadak_captures_all_four_and_steals_one_junk`, `test_random_games_keep_invariants` |
| E2 | **The jjok bonus could never trigger.** The branch that takes a junk card from the opponent was only reachable when no floor card matched the flipped card, which excludes the hand card that had just been placed there. The pair was captured but the bonus was skipped. | About 4 in 10 random games contain a jjok. | The case is detected explicitly. | `test_jjok_captures_pair_and_steals_one_junk` |
| E3 | **The rule-based player chose the wrong floor card.** It compared the two candidates in floor order, while actions 48/49 refer to them in id order. | The baseline sometimes took the card it valued less. | Candidates are sorted by id first. | `test_select_floor_actions_follow_card_id_order` |

Apart from E1 and E2 the rewritten engine reproduces the original one exactly: on 20,000
seeded random games, every game that contains neither event is identical step by step
(state, legal actions and rewards). The scoring functions agree on 20,000 random card
sets. These comparisons were run against the private code and are not part of this
repository.

### Smaller fixes

- An illegal action ended the game with a reward of -10 without marking the state as
  finished. It now raises `ValueError`.
- `MatgoEnv.observation_space` declared shape `(9, 48)`; observations are `(32, 48)`.
- `MatgoEnv.reset(seed=...)` seeded the global `random` module. It now uses the
  environment's own generator.
- The payout of a three-ppeok win (7 points) was recomputed from the capture pile inside
  the search and in the value target, giving a different number than the engine's
  reward. The engine now stores the payout in `GameState.final_score` and everything
  reads it from there.
- The evaluation script and the human-player display called the network with a 3-D
  tensor and crashed. Two tests failed for the same reason.
- Checkpoints were loaded without `map_location`, which fails when moving between
  CUDA, MPS and CPU. Checkpoints now also store the model configuration.
- The mask value for illegal logits was -1e9 in one code path and -1e4 in another. It
  is -1e4 everywhere, which is finite in float16.

## 2. Additions that are not part of the original experiments

These were added during the cleanup. They are labelled here so they are not read as
part of the 2025-2026 experiments.

- **History dropout** (`--history-dropout`, default 0.5). Inside a sampled world the
  search has no observation history for the opponent, so leaves are evaluated from a
  single observation. The original training data never contained such inputs for
  mid-game positions. Half of the training samples now drop their history. This has
  only been exercised in the small run reported in the README.
- **Score-difference evaluator** (`mcts-score`). A hand-written leaf evaluator that lets
  the search run without a network. Used to test the search in isolation and as a
  baseline.
- **Evaluation on paired deals** (`evaluate.py`, `agents/arena.py`) with Wilson intervals,
  and a strength evaluation inside the training loop. The original loop saved the
  "best" model by lowest training loss.
- **Command-line interfaces** for training, playing and evaluating, with presets. The
  original scripts were configured by editing constants in the source.
- **Tests**: 25 tests became 437 (most of the increase is one invariant test run on 300
  seeded games).

## 3. Refactoring without behavioral change

- The batched search lived in `train.py` and duplicated the single-game search in
  `agents/mcts/search.py`. There is now one implementation; a single search is a batch
  of one.
- The search takes an evaluator object instead of a network, so it can be tested
  without PyTorch models.
- Legal-action generation existed in three places. It is now `MatgoEngine.legal_actions`.
- A node's turn player was found by cloning the state and simulating every legal action
  at expansion. It is now recorded when the node is first reached.
- Padded frames are no longer passed through the card Transformer.
- Training sequences are stored once per trajectory instead of once per sample.
- Comments and docstrings were translated to English.

## 4. Removed

- A monitoring script that posted training progress to a chat bot, and a shell notes
  file. Both contained credentials.
- Development notes, an outdated training guide and one-off analysis scripts tied to
  checkpoints that are not published.
- Model checkpoints. None of them were trained with a correct search (see S1).

## 5. After the first public version

Changes made after the repository was first published (commit `d7f2c5d`).

### Bug fix

- **`--max-seq-len 1` crashed.** The earlier observations were taken with a negative
  slice, `frames[-(max_seq_len - 1):]`. For `max_seq_len == 1` this is `frames[-0:]`,
  the whole list, so a network without temporal input was handed its full history and
  rejected it. The setting had never been run. The slice is now `history_tail` in
  `agents/evaluators.py`, used by self-play, evaluation and the players.
  Tests: `test_history_tail_keeps_what_fits_before_the_current_frame`,
  `test_a_model_without_history_can_be_given_one`, `test_training_runs_without_history`.

### Corrections to reported numbers

- **Opponent "untrained network" had the wrong size.** `evaluate.py` and
  `experiments/policy_stats.py` built the untrained network with the default
  configuration (7.6M parameters) while the trained one was the small model (1.1M).
  Both now take the architecture from the checkpoint they are compared with
  (`checkpoint_model_config`, `--like`; test
  `test_untrained_opponent_takes_the_architecture_of_the_checkpoint`). README 8.3
  changed accordingly: against the
  untrained network 282 / 118 / 0 (70.5%) became 300 / 100 / 0 (75.0%), and the
  untrained policy row changed from 50.9% captures and 62.0% wins to 52.3% and 13.0%.
  The win rate of an untrained policy turned out to depend on its arbitrary go/stop
  bias, which the README now says.
- **One seed became three.** The first version reported a single training run. Its
  policy played the capturing card in 91.5% of the positions with a choice; the two
  further seeds give 73.9% and 76.1%. The README now reports all three.

### Additions

- **Seed repetitions and an ablation of the observation history** (README 8.3 and 8.4,
  `results/seeds/`).
- **Reference agents that are shown hidden cards** (`mcts-oracle-hand`, `mcts-oracle`;
  `reveal` argument of `MCTSSearcher`). Used only for the reference rows in README 8.1.
  Tests: `test_perfect_information_mode_searches_the_true_state`,
  `test_hand_reveal_keeps_the_opponent_hand_and_shuffles_the_deck`,
  `test_default_search_does_sample`, `test_unknown_reveal_mode_is_rejected`.
- `experiments/policy_stats.py` also reports how often the policy stops at a go/stop
  decision.
- **Tests**: 437 became 447.
