# Chess Chameleon

A local chess opponent that plays the London as White and the Modern as Black.
The board combines the 4M-per-color sequence model with depth-14 Stockfish.
The fitted sampler uses log style probability and tactical loss, with terms
for phase, color, and whether the best score is within two pawns of even.
The shipped phase refit uses a soft 0.5% taper. For a move below the
threshold, multiply its probability by its probability divided by 0.005,
then renormalize the full legal-move distribution. On 5,011 held-out rapid
decisions, the refit improved pre-taper log loss from 1.717 to 1.684 and
reduced the mean centipawn-loss curve gap from 2.07 to 1.75 percentage points.
Full-game strength remains unverified. The style model was trained on
rated blitz and rapid games with the repertoire player rated 2200+. The board
conditions it on rapid and 2500 ratings for both players.

## Run the local board

Use Python 3.11+ and the completed checkpoint at
`.black-training/repertoire-history-2200/policy-4000000.pt`.

```bash
python -m pip install torch numpy python-chess Flask Flask-Cors
python server.py
```

Open <http://127.0.0.1:8000/> and choose a color with **Play as**.
Use **Flip board** below the board to rotate the view. Set `PORT` for a
different local port.

### Save a practice game

Play against Chess Chameleon as either color. The board saves a PGN
automatically when the game ends. Use **Resign** to record a loss or **End as
draw** to record a draw you declare yourself. **End as draw and flag poor play**
adds a `Review` tag to the PGN for later fitting or evaluation. Wait for **Saved locally**
before leaving the page. If the server is unavailable, use **Retry save**
once it is back. **New Game** starts over without saving an unfinished game.

The PGNs are stored in the checkout at `.black-training/played-games/`, one
file per game. They contain the full move sequence, result, termination,
human side, engine configuration, and the number of undos. The saved
sequence follows the moves on the board after any undos. Keep manually
declared draws and games with undos identifiable in later analysis.

## Move API

Send `POST /api/get-move` with `fen` and the complete UCI `moves` array from
the standard starting position. A starting position can omit `moves`. The
server verifies the replay against the FEN. The response includes the sampled
UCI move, its final sampling probability and rank, and up to three eligible alternatives.
The board shows side-by-side Style Score and Tactic Score bars. Each bar
shows how many percentage points that input adds to or subtracts from an
even chance among legal moves. The sampler averages the effect of adding
each input first and second. A separate
`POST /api/move-tactics` remains available for evaluating a specified move.

## Combined self-play

Run 100 games from each of the ten starts saved by the style-only baseline,
with the same combined policy on both sides.

```bash
python self_play_combined.py --workers 8
```

The runner saves each finished game and a running count under
`.black-training/repertoire-history-2200/self-play-phase-refit-taper0.5/`. Rerun the
same command to resume. For a faster diagnostic, use `--depth 5` with a separate
`--output` directory. Use `--starts` with a JSON file containing a `starts`
map from labels to SAN move sequences to supply different starting positions.

## Corpus and evaluation

The [local dashboard](http://127.0.0.1:8001) displays saved experiment
progress, finish estimates, and benchmark curves when reports are available
under `.black-training/repertoire-experiment/`. Run
`python rapid_dashboard.py` to serve it.

The pinned [CHSM8 corpus](https://huggingface.co/datasets/LegumMagister/chsm8-pre-training)
supplies the game histories. The 4M run retains blitz and rapid, with the
repertoire player rated 2200+. The evaluator uses a separate, player-disjoint
June 2026 rapid holdout at 2500+. The final legal-move comparison is in
`.black-training/repertoire-history-2200/scale-4000000-legal-evaluation.json`.

To resume acquisition or training in this checkout, install DuckDB and run
the applicable command. Training reuses checkpoints already present.

```bash
python -m pip install duckdb
python repertoire_corpus.py --target-per-side 4000000
python train_repertoire_history.py --milestones 4000000 --balanced
```

Use `--expand-from 1000000` when backfilling an existing one-million-game acquisition.
Historical source games and evaluation reports are retained under
`.black-training/`. The board uses the 4M checkpoint for style, and earlier weight
files have been retired.
