# Notes for coding agents

Short rules for agents working in this repository; Claude Code reads them through `CLAUDE.md`. The detail is in [docs/contributing.md](docs/contributing.md) and [docs/internals/other-libraries.md](docs/internals/other-libraries.md): read them before changing the tests, the tools or CI.

## Conventions

- Set up with `uv sync`. Lint as CI's `lint` job does: `uv run ruff check .` and `uv run mypy` (strict). `uv run pytest` runs the suite against NumPy only, in parallel.
- torch and JAX are not in the project's environment. To reproduce one failing test of CI, install the pinned versions into `.libraries` as [Compare with torch and JAX](docs/contributing.md#compare-with-torch-and-jax) says. It is not for routine checks: CI makes those (below).
- Every Markdown file has each paragraph and each bullet on one line, never wrapped at 80 columns or any other width. `tests/test_markdown.py` fails on a wrapped line, and `python tools/markdown_lines.py FILE` joins one. Write pull request bodies the same way.
- Every change gets a bullet in `CHANGELOG.md` under `## Unreleased`. A change to CI, the tests or the tools goes under `### Internal`; add that heading if it is missing. One line per bullet, in the file's voice.
- A property-test failure is never "pre-existing on `main`" or "unrelated to this change": file it as an issue with the failing case Hypothesis printed (unless one is open), pin it with `@example(...)`, and fix it or leave it filed. Local runs replay every worktree's failures, so one another session found shows up in yours: that is a bug on `main`, not noise. [When a property test fails](docs/contributing.md#when-a-property-test-fails) gives the details.
- Generated files are regenerated, never edited by hand: `_tables.py`, `_libraries/*_types.py`, `_libraries/raises.py`, `_found.py`, `tools/comparison.json`, the golden capture. [docs/contributing.md](docs/contributing.md) gives each command.

## Heavy checks run on CI, not locally

The local machine may be shared and busy. Run only cheap checks on it, and let the pull request's CI run the rest.

- Locally, only: `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and the NumPy-only suite (`uv run pytest`) or the one test file being changed (`uv run pytest tests/<file>`). Profiling a small subset in a single process is fine when hunting a cost.
- Never locally: the JAX or torch `properties` command at full size, the `libraries` checks, eager cross-checks (`SHAPERULES_ORACLE_EAGER=1`, `--eager`) or timing runs. Never two heavy runs at once.
- Push early to a branch with a pull request. Its CI runs the JAX and torch property tests and the `libraries` checks the change touches, and its job durations are the numbers the pull request gives (below).
- When a job fails, find it with `gh pr checks <n>`, read its log with `gh run view <run-id> --log-failed`, fix, and push once. Do not reproduce a whole CI job locally, and do not push many small guesses: each push to a pull request cancels the run before it (the `concurrency` group of `ci.yml`) and starts 7 to 21 jobs, which queue behind the account's other jobs.

## Anything that touches JAX: CI's cost first

JAX called eagerly compiles one XLA program per function, element types and shapes, a few ms each, and runs it once. Hypothesis draws new shapes all the time, so an eager JAX call in a property test is mostly compile time. Even making an array from NumPy's, `jnp.asarray(np.zeros(shape))`, compiles for each new shape. And every JAX check runs twice, once per mode, `jax32` and `jax64`.

Where JAX runs in CI:

- `properties` in `.github/workflows/ci.yml`: `JAX (property tests, jax32)`, `JAX (property tests, jax64)` and torch's, each on a runner of its own, run `tests/test_shape_rules.py`, `tests/test_runs.py`, `tests/test_advanced_indexing.py` and `tests/test_by_value.py` with `-n auto --dist worksteal`, `SHAPERULES_EXAMPLES=100` and `SHAPERULES_RUN_EXAMPLES=30`.
- `libraries` in `ci.yml`: one job per entry of the `plan` job's `LIBRARIES` list that must measure, eight of them JAX's (shapes, element types, tables and element-type exceptions, per mode).
- `JAX (profile, jax32)` and `JAX (profile, jax64)` in `ci.yml`: `tools/check_profile.py`, one mode on each runner. The `plan` job gates them as it gates the others: they run when a pull request touches what they read (`profile_reads`), and a state that has passed in the same week starts no job.
- `.github/workflows/libraries-weekly.yml`: `JAX (property tests, eager, jax32)` and `(…, jax64)` run the `properties` command with every call run, about twenty minutes a mode, beside the latest versions and the recording job.

MLX and array-api-strict run no JAX, but their checks share the `plan` job: `MLX and array-api-strict (profiles, property tests, by-value tests)`, the `light` job of `ci.yml`, is one runner whose steps are MLX's profile, property tests and by-value tests and array-api-strict's tables, element-type exceptions, profile, property tests and by-value tests, each decided by `plan` with the other libraries' checks of its kind (an entry with a `step`, the step's name), about a minute in all; the weekly recording job runs both too.

The runners are GitHub-hosted, 4 vCPUs each. The account runs about 20 jobs at once, and waiting for a runner, not running, was the bottleneck. The target is each JAX property job and each `libraries` job under about ten minutes on CI, about 1,100 CPU-seconds over four workers. `tests/test_by_value.py` calls JAX eagerly on purpose, since some of JAX's bugs are differences between a call traced and the same call run, and it is the largest share of the JAX property jobs: check its cost on CI before adding to it.

The cheap paths are already there, in `_Jax` of `tools/libraries.py`:

- `made`, the oracle of the swapped property tests, traces the call with `jax.jit(f).trace(...)` over the `ShapeDtypeStruct`s `operand` gives; it runs the call only where tracing cannot answer, `repeat` by a list of counts and `tile` by a negative count.
- `result`, the element-type tables, traces and lowers (`.trace(...).lower()`), since JAX makes some refusals only when lowering.
- `answer`, the comparison's shape grid, uses `jax.eval_shape`.
- JAX's traceback filtering is off: it costs 2 to 3 ms a refusal.
- `SHAPERULES_ORACLE_EAGER=1` for the tests and `--eager` for `tools/compare_libraries.py` and `tools/generate_tables.py` force every call to run; the answers must not change.

### Before adding a JAX call, test, table or workflow step

1. Name the CI job that will run it and how often: every pull request, every push to main, or weekly. Estimate what it adds to that job.
2. In anything that runs on a pull request, use the traced paths above, not eager calls. A check only an eager call can make, such as a refusal JAX makes only when lowering or compiling, goes in `libraries-weekly.yml`.
3. Where running the call is the point of a test, say why in the test, keep the number of calls small, and give its cost on CI in the pull request.
4. Take the before and after from CI, not from local runs: the after from the pull request's run, the before from the latest run on `main` in which the same job ran. Put both durations in the pull request body.
5. Add every new file a JAX check or the property tests read to the `plan` job in `ci.yml`: to the entry's `reads` (and `pins` for a new library) for a `libraries` check, to the one `reads=` line of the step for the property tests. A file not listed never measures a check again on a pull request. A file every entry reads, `tools/libraries.py`, `tools/generate_tables.py`, the pins or `ci.yml` itself, makes all thirteen `libraries` checks and array-api-strict's two, all three property jobs and MLX's and array-api-strict's property tests measure when touched.
6. When the cost changes, update the numbers in the comments of `ci.yml` and `libraries-weekly.yml` and in the two docs pages above.
7. Add no CI job or matrix entry without saying in the pull request what it costs in runner minutes a run and in places in the queue. Prefer adding to a job that exists.

### Read CI's timings

A job's duration on its 4-vCPU runner is its cost. List a run's jobs with their times, or open the run's page:

```sh
gh run view <run-id> --json jobs --jq '.jobs[] | [.name, .conclusion, .startedAt, .completedAt] | @tsv'
```

Each job's `.steps[]` has the same fields, to leave out the install step. `gh run list --branch main --workflow ci.yml` finds main's runs, for the before.

The `plan` job starts no job for a check whose `reads` the pull request does not touch, or whose state has already passed (on main or on this pull request, in the same week); its summary lists what each check does on the run. A pull request that must measure a check again has to change a file of that check's `reads`. Otherwise the check has no job and no timing, and when no check of `libraries` or `properties` measures, that job shows as skipped.

To reproduce one failing test of a property job, from `.libraries`, with few examples, never for timing:

```sh
JAX_PLATFORMS=cpu SHAPERULES_ORACLE=jax32 SHAPERULES_EXAMPLES=10 SHAPERULES_RUN_EXAMPLES=10 .libraries/bin/python -m pytest -p no:cacheprovider -q -n 0 tests/test_shape_rules.py -k <test>
```
