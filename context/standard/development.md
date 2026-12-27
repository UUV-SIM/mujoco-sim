# Development standards

Reuse existing modules and dependencies. Python uses the `.venv` environment that uv syncs from `pyproject.toml` and `uv.lock`, with Python 3.12 tested for ROS 2 Jazzy. Do not change the shared environment or add dependencies without a reason. Keep configuration separate from source and preserve existing entry points and profiles. Validate inputs and surface errors instead of silently changing simulation behavior. Keep logs useful without exposing credentials or raw logs.

Inspect the relevant call path before editing, reproduce failures where practical and test behavior at its boundary. Use `make agent-check FILES='path ...'` for change-based selection. Broaden to `make test`, `make test-jazzy`, integration or benchmarks when affected. Run `make docs-check` for publishing, and include reproducible commands and evidence in technical documents. Respect repository English-language guidance and `tests/test_project_language.py`.

Mark a test `slow` when it takes 8 s or longer in CI. A check that every pull request needs can stay unmarked if it takes only slightly longer. Pull requests skip slow tests, and the push to `develop` runs them. Before merging a change to physics, vehicle packages or sessions, start the full run with `gh workflow run simulator.yml --ref <branch>`. A local `make test` skips the GPU tests without CUDA and the CAD tests without the [prepared assets](../../docx/subsea.md#manufacturer-models).

Report what was actually run and any missing hardware, data, ROS or GPU prerequisites. A successful average rate does not establish per-step deadlines. For architecture changes update `context/project/architecture.md` and the applicable user-facing documentation. For decisions, use `make agent-report KIND=decision`; for tests and experiments use `KIND=test`, `KIND=benchmark`, or `KIND=experiment`.

When updating a subsystem, use the recommended contexts emitted by `make agent-check` and confirm they still match public commands, interfaces, physics assumptions and measured evidence. A clean syntax check alone cannot confirm those decisions. Change the shared status only for durable findings. Machine-written reports stay local.
