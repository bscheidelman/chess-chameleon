# Chess Chameleon

Use this `Chess Cam` folder as the checkout for <https://github.com/bscheidelman/chess-chameleon>.

## Working with Ben

- Ben is new to Codex. Lead with the result in plain language, then briefly explain unfamiliar workflow choices and what the checks prove. Make routine, reversible decisions and surface tradeoffs that change the product direction.
- Give Ben a direct recommendation. For every proposed KPI, state the product goal it measures, its exact calculation and comparison population, which direction is better, and how it will inform the decision. Label implementation diagnostics separately from product KPIs.
- Before handing back a meaningful change, update this file when a durable decision, verified setup detail, project constraint, or recurring collaboration preference has changed. Replace stale guidance. Put setup commands in the README and detailed experiments with the relevant code or results. Keep this file short enough to use at the start of every chat.
- Preserve existing local changes. Review the diff and report what was verified, what you assumed, and what remains open.

## Scope

- Keep the local board, game history, shipped weights, and tools that produce or verify them. Build dashboards, progress monitors, throwaway comparisons and one-off analyses outside the source tree. Keep historical source games, scored decisions, reports, resumable checkpoints and PGNs under ignored `.black-training/`. Never delete these as part of code cleanup.
- Keep one scoring path in `gameplay.py` for the board, self-play and offline scoring. Keep HTTP concerns in `server.py` and replay, adjudication and PGN persistence in `game_records.py`. Store play-only weights in `models/`. Refit into a separate directory. Changing the deployed sampler is a product decision.
- Keep browser recognition separate from move selection. Prototype only on the local board. Online play requires a disclosed, authorized bot integration. Chess.com automation requires prior authorization.

## Product and evaluation

- Aim for the feel and playing strength of a 2500 Lichess rapid specialist. London as White, Modern as Black. Check Black against e4, d4, c4 and Nf3 including transpositions. The 4M-per-color model learns from 2200+ repertoire movers in blitz and rapid. Use complete standard-start UCI histories. Exclude BOT accounts and split by game and player before extracting decisions. Keep clock inputs out for now.
- Score every legal move at Stockfish depth 14 from the current FEN. Use the phase refit and soft 0.5% taper through the opening and middlegame. At 26 or fewer total non-pawn material points use the fixed-2500 mistake-frequency head. Apply winning-distance v1 to all middlegames and material endgames regardless of advantage. Preserve genuine human mistakes and losses. Avoid hand-written behavior corrections.
- For move prediction prefer lower mean negative natural log probability of the observed human move on identical fresh rapid decisions. Report each color and phase, aiming for 1,000 independent test decisions per cell. Separate strict repertoire positions from broader 2500+ samples and 2200–2499 from 2500+. Keep exact 10+0 and low-clock-truncated CHSM8 separate from full PGNs. Historical holdouts have been inspected.
- For calibration compare observed picks against summed model probabilities for the same candidates on the same positions. Use exact recurring openings, then move type, loss and probability bands in sparse endgames. Smaller absolute frequency gaps mean closer human play. Check immediate mates separately from longer forced wins and review Black winning middlegames before another refit. Use fresh held-out checks during iteration. Only full games can establish conversion and strength. Both remain unverified.
- Historical evidence lives under `.black-training/`, including `repertoire-history-2200/`, `repertoire-experiment/`, `optimization-shipping/final.json` and `played-games-analysis/`. Keep the pre-25...Rd8 and pre-27...g5 positions from the Black practice draw and the london_nf6-0001 mate case for regressions. Separate board results from declared draws, undos, poor-play flags and player-adjudicated results.

## Local verification

- This checkout tracks origin/main. Use its optimization virtual environment and Stockfish 19 as described in README. After gameplay changes verify both colors via the move endpoint and compare self-play probabilities. Do not overwrite live models, games or evaluation reports in checks.
- Keep board rotation independent of player color and the analysis panel scrollable at fixed height. Show move probability, rank, three alternatives when available, signed Style and Tactic contributions on one scale, then the endgame and learned adjustments. The contributions plus uniform probability must recover the sampled move probability.
- Keep React 18 and Babel 7 compatible in the browser build. On HTTP 429 from Lichess, back off instead of increasing parallel connections.
