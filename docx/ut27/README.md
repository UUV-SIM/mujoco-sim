# UT27 supplementary material

- **Current article** — [Rev11 PDF](rev11/main.pdf) · [Source and five supplements](rev11/README.md)
- [Rev10 PDF](rev10/main.pdf) · [Source and five supplements](rev10/README.md)
- [Rev9 PDF](rev9/main.pdf) (historical manuscript only)

## Earlier supplementary material

This public subset includes three PDFs, five aggregate tables and the protocol and results for Figure 13. The raw recordings, per-run traces, masks, checkpoints and other supporting files mentioned in the supplements are outside this subset. The tables alone cannot reproduce the trials.

- [Methods](methods.pdf) describes the immersed vehicle model, propulsion and calibration.
- [Long replay](long-replay.pdf) compares four configurations on one previously studied drive.
- [Experiments](experiments.pdf) covers numerical sensitivity, firmware tests, training and contact.

## Replay scores

[Replay scores](data/scores.csv) gives six root mean square errors with equal weight per release. The designs use twelve 30 s restarts or one continuous 383.4 s replay. Positive 10 Hz samples count toward depth and attitude. Only paired finite observations count toward surge and sway. Column names specify units.

Each `prefix` runs through the stated horizon. `shared_pre_exit` restricts each group to times before its first exit. `without_r220` omits the 220 s start. Blank scores in `missing` rows mean the run ended early.

The replay uses [DFKI BlueROV2 data, v3](https://doi.org/10.5281/zenodo.17360027) by J. Khanmeh, B. Wehbe, E. Simetti and G. Indiveri (2025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed frames, interpolated observations and calculated relative motion and errors.

## Valve stress screen

[Valve metrics](data/metrics.csv) lists one batch per controller and lateral half-width. The Newton CUDA direct task used privileged observations in still water. Scripted feedback and the frozen deterministic PPO policy from update 90 reused seeds 630000000–630000127 at each width. Only the uniform lateral range changed, from ±18 to ±30, ±40, ±50 and ±60 mm. Axial distance stayed within 120–180 mm and height within 15 mm of 55 mm below the shaft.

Each episode allowed 75 decisions of up to 100 ticks at 2 ms per tick. Strict success required all of the following.

- Both fingers applied at least 0.5 N each for 50 consecutive ticks before the valve passed 5°.
- Bilateral contact covered at least 76.5° of the first 85° with no gap over 100 ms.
- After release, the valve stayed at 85–95° and at most 5°/s for 2 s with zero load and at least 12.15 mm of stroke.
- The vehicle retreated at least 0.50 m without a fault.

A flagged collision or load above 500 N counted as unsafe. Timeouts counted as failures. The stricter `gap_free` count excludes even a single missed contact tick during the turn.

Both controllers succeeded on 128 of 128 starts in every batch. The training trigger required both controllers to lose at least 13 successes at ±60 mm relative to ±18 mm, so no retraining followed. These paired samples include easy starts and reuse earlier evaluation seeds. They cannot establish endpoint robustness, controller equivalence or field safety.

## Figure 13. Lateral force pulses

The original screen varied the starting offset. The [pulse protocol](valve-pulse/protocol.md) kept the original ±18 mm lateral range and scheduled a 500 ms force pulse once the valve reached 30° with a confirmed grip.

The [fresh results](valve-pulse/results.md) compare three controllers on 128 paired starts at each of 12 force levels. The retrained policy timed out before the trigger on every start. Its zero unsafe count cannot establish disturbance tolerance.

- [Outcomes by force and controller](valve-pulse/metrics.csv) separate the pulse screen used to decide whether to train (`screen`) from the fresh comparison (`test`).
- [Paired differences](valve-pulse/paired.csv) include pointwise intervals in percentage points.
- [Training and validation counts](valve-pulse/training.csv) distinguish threshold crossings from windows that actually began.
