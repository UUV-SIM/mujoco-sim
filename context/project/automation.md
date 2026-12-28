# Repository automation

Open the simulator checkout as the primary Codex project. A plain terminal can use the same commands. The initial installation on this checkout is local. A new checkout needs `make agent-install` once. Installation does not start a machine-wide service.

## Commit hooks

[mise](https://mise.jdx.dev/) installs the lint tools, the pnpm packages and the commit hooks:

```bash
mise install
```

Installing a single tool, such as `mise install python`, adds the hooks too. mise only warns when this setup fails, so check its output. CI sets `MISE_NO_HOOKS=1` to skip it.

| Hook       | What it checks                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------- |
| pre-commit | Secrets in staged changes, Markdown, shell scripts and GitHub workflows. The steps are in `hk.pkl`. |
| commit-msg | The commit message, with the rules in `commitlint.config.mjs`.                                      |

- Write the subject as `type(scope): subject`, in the imperative and with at most 50 characters. For the allowed types and scopes, see `commitlint.config.mjs`.
- The pre-commit hook may rewrite files and stage the result. Review it with `git show` after the commit.
- Stage files with `git add` before `git commit`. After `git commit <path>`, the index can keep the version from before the rewrite. Run `git add <path>` to correct it.
- To skip the hooks once, use `HK=0 git commit`.

These hooks are separate from `make agent-install` below, which keeps and runs them.

## Local controls

| Command                           | What it runs                                                                                                                                                                                                |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `make agent-status`               | Read branch, history, drift, current validation, actual Git hook path and watcher status.                                                                                                                   |
| `make agent-install`              | Check templates and skills, chain previous hooks for this checkout, refresh the local record and start one watcher. Repeat to refresh the dispatcher.                                                       |
| `make agent-setup`                | Reuse the existing virtual environment. A missing base installation uses `make setup`. Check package compatibility and runtime imports. Install optional dependencies through the existing project targets. |
| `make agent-build`                | Compile simulator, tools and automation Python into an ignored cache.                                                                                                                                       |
| `make agent-run`                  | Run 20 headless BlueROV2 CAD physics steps.                                                                                                                                                                 |
| `make agent-check`                | Check changes and run bounded tests with CUDA hidden. Use `FILES='uuv_mujoco/sim/physics/blue_displacement.py'` or `BASE=HEAD~1` to narrow or change the selection.                                         |
| `make agent-test`                 | Run the selected tests. Without changes run the standard suite.                                                                                                                                             |
| `make agent-verify`               | Inspect changes, select fuller tests, build, integration, documentation or timing checks, and refresh drafts on success. Inspect skipped capabilities explicitly.                                           |
| `make agent-integration`          | Run 2,000 headless steps with native Zenoh. It does not command a physical vehicle.                                                                                                                         |
| `make agent-benchmark`            | Repeat a BlueROV2 trial twice, store timing, hardware and hashes, and compare matched runs.                                                                                                                 |
| `make agent-profile`              | Capture cProfile stats separately from comparable timing.                                                                                                                                                   |
| `make agent-review`               | Summarize changes and impact, run static checks and create local review, PR and commit drafts.                                                                                                              |
| `make agent-docs BASE=HEAD`       | Use the existing documentation build, API manifest and compatibility checks. Choose the actual comparison revision for a release.                                                                           |
| `make agent-report KIND=progress` | Render a local draft. Other kinds include `commit`, `pr`, `issue`, `feature`, `bug`, `review`, `decision`, `test`, `benchmark`, `experiment`, `release` and `handoff`.                                      |
| `make agent-handoff`              | Update local state and the current handoff from Git, recorded checks and [shared status](status.md).                                                                                                        |
| `make agent-watch MODE=start`     | Start the watcher. Use `MODE=status`, `MODE=once` or `MODE=stop` to inspect, run one check or pause.                                                                                                        |
| `make agent-selftest`             | Check discovery metadata and isolated event, installation, error, selection and measurement tests.                                                                                                          |
| `make agent-uninstall`            | Stop watching and remove this checkout's Git include. Prior hooks and all evidence remain. Tracked skills stay available.                                                                                   |

Use `DRY_RUN=1` to preview commands. Static inspection can still report real errors. `AGENT_TIMEOUT` sets the time limit per child process in seconds. A busy watcher retries after a conflicting operation. Commands fail on invalid inputs or a failed required check. After fixing the cause, rerun the affected command. Hooks never stage files. Commit subject feedback is advisory. Nothing here creates commits, posts reviews, tags releases or pushes on its own.

## Events and evidence

- A running watcher observes tracked and non-ignored untracked paths, including deletions. A burst of saves is combined after a short quiet period. It ignores local results, builds, simulation output, caches and virtual environments. The rules in `scripts/automation/impact.py` also decide which tests, contexts and follow-up checks apply. Changes to build inputs trigger a short Python compilation check. Long trials are never started by the watcher.
- The six installed hooks run on pre-commit, commit-msg, post-commit, pre-push, post-merge and post-checkout. Pre-commit exports the Git index to a temporary directory. Pre-push uses the outgoing object IDs and isolated local checkouts. Git LFS receives the original push input after local checks pass. Changing branches and merging refresh the handoff and environment summary without reinstalling dependencies. Run `make agent-status` on re-entry. Use `make agent-install` to resume after reboot or a deliberate uninstall.
- CI has one workflow file for each purpose: `check.yml` for the automation self-test, the Python compilation and the static checks of pull requests, `headless.yml` for short simulator runs, `simulator.yml` for tests on the GPU runner (manual runs include the slow tests) and the changed-path checks of pushes and manual runs, `slow.yml` for the slow tests every night on `develop` and on pushes to `main` and release branches, and `developer-docs.yml` for the documentation. A nightly run takes its steps from `slow.yml` on `main` and its code from `develop`. A change to the setup, the Make targets or the tests that needs a new `slow.yml` can break it until that file is on `main`. To reproduce a nightly failure, test the commit in the run summary, because a re-run checks out the latest `develop`. GitHub needs the workflow files on the remote to run them. No credentials belong in templates, traces or reports. Commit only shared technical context and small reproducible evidence. Review generated drafts before sharing them.
- Read `.agent-local/state.json`, `handoff.md` and `latest.json` under `.agent-local/`. Per-command records in `results/` retain outcomes and bounded diagnostics. `reports/` holds drafts and `benchmarks/` holds the original numerical traces, summaries, SVG timing plots and baseline pointers. Use `watch.json` and `watch.log` to diagnose automatic checks. Preserve original trials rather than overwriting a result. No generated report is automatically staged.

## Benchmark interpretation

Use `DEVICE=cpu` or `DEVICE=cuda`, `REPEATS=2`, `AGENT_SECONDS=1` and `SCENARIO=partial` for a short waterline trial. `SCENARIO=cycle` exercises a PWM pattern. The first completed eligible measurement for each condition set supplies the local reference. To request a specific one, pass `BASELINE=/path/to/benchmark-directory`. An incompatible explicit baseline causes a separate error. The tool reports the 0.5 ms physics budget and uses a 10% relative P99 increase as a local regression warning threshold. Repeat noisy measurements under equivalent load and inspect units before attributing a regression to code.

Only smooth, contact-free comparisons with established thresholds can pass numerical gates. Other scenarios expose errors without granting a numerical pass. GPU samples are device-wide. Unpaced trials cannot establish closed-loop deadlines. Use the [separate station procedure](../../docx/validation/bluerov2-cad.md) for paced latency, sensor delivery and local ArduSub. Launch interactive Viser with `make blue` when controls change and review fresh screenshots.

The repository uses [repository skills](https://developers.openai.com/codex/skills/) and [Git hook events](https://git-scm.com/docs/githooks).
