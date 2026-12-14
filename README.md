# Chess Chameleon

Play a local London specialist as White or a Modern specialist as Black.
The goal is the feel and strength of a 2500 Lichess rapid player. Full-game
strength has yet to be measured.

## Play

Use Python 3.11+ and Stockfish 19. Set `STOCKFISH_PATH` to the executable,
put it at `.stockfish/stockfish`, or install `stockfish` on PATH. All five
play-only model files are in `models/`. The browser loads libraries and
fonts from CDNs, so it needs an internet connection.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy python-chess Flask
python server.py
```

On the existing Mac, use `source .black-training/optimization-venv/bin/activate`
instead of creating a new environment. Open <http://127.0.0.1:8000/>.
Set `PORT` to change the port. Choose your side with **Play as**. **Flip board**
rotates the view independently.

Completed games save automatically in `.black-training/played-games/`.
**Resign** records a loss. Declared draws, poor-play flags and undo counts
are tagged separately. Only the retained line appears in the PGN. Wait for
**Saved locally** or use **Retry save**. **New Game** discards unfinished play.

## Where to make a change

| Change | Owner |
| --- | --- |
| Board and move explanations | `index.html` renders the response from `gameplay.py` |
| Local HTTP API | `server.py` serves the board, requests moves and saves games |
| Replay, adjudication and PGNs | `game_records.py` |
| History model and legal move probabilities | `repertoire_policy.py` |
| Stockfish search | `engine_scores.py` |
| Phase features and taper | `human_moves.py` |
| Endgame choice and winning-distance adjustment | `endgame_policy.py` and `winning_policy.py` |
| Corpus, cached decisions and fitting | `repertoire_corpus.py`, `scored_games.py` and the corresponding `train_*.py` |

The same-origin board sends `POST /api/get-move` with `fen` and the full UCI
`moves` array from the standard start. The server checks the replay. Stockfish
sees only the current position. The style model sees the history. The response
includes `best_move` in UCI and `analysis` with probability, rank and up to
three alternatives. `POST /api/completed-game` saves the PGN once per game ID.

At depth 14, the phase model combines style and tactics over every legal move
and tapers probabilities below 0.5%. The opening lasts through move 12 unless
material has already dropped to 26 or fewer non-pawn points across both sides.
At that threshold the fixed-2500 endgame model chooses how much probability
to assign to each loss band and how to divide it among moves. Winning-distance
v1 adjusts all middlegames and endgames. The board's signed contributions add
to the uniform chance to recover the sampled probability.

## Verify

```bash
python -m unittest discover -s tests
python self_play_combined.py --workers 8
```

The second command is a long optional run of 100 games per start across ten
positions. Rerun to resume under
`.black-training/repertoire-history-2200/self-play-winning-distance-v1/`.
Configuration checks include file hashes. Use a fresh `--output` for runs
made with a different checkpoint file, including the older training bundle.
Use `--starts` with a JSON `starts` map of names to SAN prefixes. Depths other
than 14 exercise the phase model alone.

## Rebuild the style model

On macOS or Linux with curl, run from the checkout root. The pinned
[CHSM8 corpus](https://huggingface.co/datasets/LegumMagister/chsm8-pre-training)
supplies 2200+ repertoire movers in rapid and blitz. Acquisition and training
are separate resumable steps. Complete acquisition before training.

```bash
python -m pip install duckdb scipy
python repertoire_corpus.py --target-per-side 4000000
python train_repertoire_history.py --milestones 4000000 --balanced --export .black-training/refit/repertoire-4000000.pt
```

Use `--expand-from 1000000` for acquisition backfill from a 1M corpus.
SQLite games and resumable checkpoints stay under
`.black-training/repertoire-history-2200/`. Export strips optimizer state.
Compare two style models on the same reserved June 2026 rapid decisions with
`python evaluate_repertoire_history.py --baseline models/repertoire-4000000.pt --candidate .black-training/refit/repertoire-4000000.pt --output .black-training/refit/style.json`.
Lower mean negative natural log probability of the human move indicates
better prediction. Check both colors and report coverage separately.

## Refit the sampler

These commands use retained **local scored samples**. A clean checkout can
play without them. The historical caches include the exact cohorts, splits
and engine results used for fitting. Keep them with the original reports.

```bash
python train_phase.py
python train_endgame.py
python train_winning.py
```

Outputs go to `.black-training/refit/`. Each fit uses the frozen upstream
models in `models/`. Review candidates before replacing any deployed weights.

- Phase fitting uses `repertoire-experiment/{sample.json,positions.jsonl}`.
- Endgame fitting uses the same pair under `optimization/`, excluding test rows.
- Winning-distance fitting uses the split benchmark under
  `repertoire-experiment/holdout-1000/`, plus `optimization/`,
  `optimization-v2/` and `optimization-shipping/`. It splits by mover and
  reserves shipping endgame movers for testing. Prior models may have seen
  these players. Treat these comparisons as historical evidence.

All paths above are under `.black-training/`. To score a new JSON array of
decisions, run `python scored_games.py sample.json positions.jsonl` with a
new output path. Each decision needs a UCI `history` array and the UCI move
`played`. Keep rating, player, game, phase and split metadata in the sample.
Re-scoring can change search results and order. Preserve the original caches.
