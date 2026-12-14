# Development

This page is for someone changing shaperules: how to set up, test and lint, how each generated file is written again, how the rules are held against torch and JAX, how a release is made, and where everything lives. The [repository layout](#repository-layout) is the map; [Add a shape rule](#add-a-shape-rule) is the checklist for the commonest change.

## Set up

The project uses [uv](https://docs.astral.sh/uv/). From a checkout:

```sh
uv sync
```

This creates the environment with the development tools: pytest, Hypothesis, NumPy, ruff and mypy. NumPy is a development dependency only. The package itself depends on nothing.

## Run the tests

```sh
uv run pytest
```

One command runs everything that is a test:

- the unit and property tests in `tests/`;
- the examples in the docstrings under `src/`;
- the examples in `README.md` and in every page under `docs/`.

The run is parallel and takes a few seconds.

Most property tests draw 400 examples per rule by default, set by `SHAPERULES_EXAMPLES`; the tests of the size algebra in `tests/test_dims.py` draw 500 under the same variable. The tests of runs of axes in `tests/test_runs.py` draw 150 per rule, set by `SHAPERULES_RUN_EXAMPLES`, and `tests/test_repairs.py` draws a quarter of the first count and a third of the second. A long run raises both:

```sh
SHAPERULES_EXAMPLES=20000 SHAPERULES_RUN_EXAMPLES=5000 uv run pytest
```

Do a long run after changing a rule or the size algebra.

The tests that decide `broadcast`, `index` and `reduce` (see [From tested to proven](internals/deciding.md)) draw 150 examples per rule, and `SHAPERULES_DECIDED_EXAMPLES` draws more. The report of the pieces the sizes 0 to 3 never enter is

```sh
uv run python -m tools.unreached_pieces
```

To run against another NumPy, as CI does:

```sh
uv run --with 'numpy==2.1.*' python -m pytest
```

On a push to `main` CI runs the suite on six pairs of Python and NumPy, Python 3.11 to 3.13 with NumPy 2.1 and Python 3.11, 3.13 and 3.14 with the latest. On a pull request it runs the two ends, Python 3.11 with NumPy 2.1 and Python 3.14 with the latest.

### When a property test fails

Where a property test draws its examples, and where a failure it finds goes, depends on the run. `tests/conftest.py` picks the Hypothesis profile before any test module makes its settings:

- A pull request's CI draws the same examples on every run: Hypothesis's own `ci` profile, which it loads on CI, seeds each test from its source and keeps no database. A red on a pull request is then the change's own, never a new draw.
- A push to `main` draws new examples in each of its six `test` jobs (`SHAPERULES_HYPOTHESIS=explore`), at the same budgets. When one fails, the `report` job files it.
- The nightly workflow, `.github/workflows/properties-nightly.yml`, runs the NumPy suite with new draws and larger budgets (`SHAPERULES_EXAMPLES=8000`, `SHAPERULES_RUN_EXAMPLES=3000`, `SHAPERULES_DECIDED_EXAMPLES=3000`, the budgets of the local runs that found #227 to #231), and keeps its example database between nights with `actions/cache`, so a failure it found is replayed first every night until it is fixed.
- A local run draws new examples, saves what fails in this checkout's `.hypothesis/examples`, and replays every other worktree's and the main checkout's database read only. A failure one worktree found fails in all of them; a replay that passes deletes it only from the checkout that ran it. `SHAPERULES_HYPOTHESIS=alone` uses this checkout's database only. The header of `pytest`'s output says which profile ran.

On CI, `tools/file_property_failures.py` files each failure Hypothesis found as an issue titled `Property test fails: <file>::<test>`, or comments on the open one, with the failing case, the `@reproduce_failure` line, the run and the commit. `--dry-run` prints what it would file.

A failure found anywhere is never left as "pre-existing" or "unrelated". Whoever sees it, on CI or locally, in their own change or not:

1. Files it, unless an issue for it is open: the test, the failing case Hypothesis printed and the commit.
2. Pins the case on the test with `@example(...)`, so every pull request's CI runs it from then on.
3. Fixes the rule (or the test, where the test is wrong) and closes the issue.

The `@reproduce_failure(...)` line Hypothesis prints replays a case exactly while you work, and is never committed.

## Lint and type-check

```sh
uv run ruff check .
uv run mypy
```

mypy runs in strict mode on `src/shaperules`. CI runs both.

## Regenerate the tables

`src/shaperules/_tables.py` holds the result types of NumPy's ufuncs and reductions, and `src/shaperules/_libraries/numpy_types.py` NumPy's element types: the promotion of two, `can_cast`, an array beside a Python number and the type of a Python number alone. Both are generated and must not be edited by hand:

```sh
uv run python tools/generate_tables.py
```

The script asks the installed NumPy and rewrites the files. Before it writes, it checks that the fold the package makes of the promotion of two equals NumPy's own promotion on every set of two or more of the fourteen types, and beside Python numbers, and stops with the counterexamples if not. Regenerate when a new NumPy adds a ufunc or changes a result type, and commit the new files. The tests in `tests/test_tables.py` and `tests/test_element_types.py` fail when the shipped tables differ from the NumPy under test, so a stale file cannot pass CI.

Generate with the newest NumPy the project supports. A ufunc that an older NumPy lacks is skipped when the tables are tested there.

torch's, JAX's, MLX's and array-api-strict's element types and tables, `src/shaperules/_libraries/torch_types.py`, `jax32_types.py`, `jax64_types.py`, `mlx_types.py` and `array_api_strict_types.py`, are generated the same way, each in a process of its own, in the environment of [Compare with torch and JAX](#compare-with-torch-and-jax):

```sh
.libraries/bin/python tools/generate_tables.py --library torch
.libraries/bin/python tools/generate_tables.py --library jax32
.libraries/bin/python tools/generate_tables.py --library jax64
.libraries/bin/python tools/generate_tables.py --library mlx
.libraries/bin/python tools/generate_tables.py --library array-api-strict
```

Each asks the library for its type list, the promotion of two, `can_cast` under each casting rule it takes, Python numbers, its ufuncs, reductions and products over its own types, and Python ints, floats and complex numbers by value at the probes (`INT_PROBES`, `FLOAT_PROBES`, `COMPLEX_PROBES`), in every ufunc, in `result_type` and in the products, and checks the fold the package makes of the promotion of two against the library's own promotion of several before it writes. `--check` asks again and compares with the file, as the `libraries (torch tables)`, `libraries (jax32 tables)`, `libraries (jax64 tables)` and `libraries (mlx tables)` jobs of CI do on the pinned versions, and for array-api-strict a step of the light job. MLX's `result_type` takes no Python number, so its tables hold none beside a type (`Dtypes.numbers_promoted`); array-api-strict's takes none alone, which the generator's proof reads from its list `NEEDS_AN_ARRAY` and the profile from `Library.numbers_alone_promoted`. JAX's cells are traced and lowered rather than run, since run eagerly each is compiled first ([Other libraries: measured](internals/other-libraries.md#element-types)); `--eager` runs them, which takes several times as long and must give the same file. Regenerate after raising a pin, and commit the files.

`src/shaperules/_found.py` holds the [found rules](guide/found-rules.md) shipped for NumPy functions. It is generated the same way:

```sh
uv run python tools/find_rules.py
```

The functions are listed in the script. `tests/test_found.py` finds each rule again on the NumPy under test and fails on any difference.

## The golden capture

`tests/golden/numpy.json.gz` records the full answer of every public rule on fixed grids of calls, about 272,000 of them: the repr, every field of a refusal, `doubts`, `partial` and the cases. `tests/test_golden.py` makes the calls again and fails on any difference, with the first few calls that changed. It guards the restructuring of the rules into libraries ([Other libraries](internals/other-libraries-design.md)), which must change nothing, down to the messages.

A change to a message, a likely reading or the cases is meant to fail it. When the change is intended, write the file again and commit it with the change:

```sh
uv run python tools/golden.py
```

`--check` compares without writing, and `--show GROUP` prints the calls of a group with their answers. The grids are in `tools/golden.py`. Left out: `dtypes.ufunc_table` and `functions.find_rule`, which ask NumPy at run time, and the helpers of `dims`, `forms`, `cases` and `facts`, which return sizes and conditions rather than answers.

## Compare with torch and JAX

`tools/comparison.json` holds what NumPy and torch, JAX in both modes, array-api-strict and MLX answer to the same calls, and [Other libraries: measured](internals/other-libraries.md) is generated from it. The libraries are not in the project's environment. Install the versions of `tools/libraries-pinned.txt` beside the checkout, torch from its CPU index and MLX with its CPU build on Linux, `mlx-cpu`, which the file pins there, and measure:

```sh
uv venv --python 3.12 .libraries
uv pip install --python .libraries/bin/python --torch-backend cpu -r tools/libraries-pinned.txt
uv pip install --python .libraries/bin/python -e .
.libraries/bin/python tools/compare_libraries.py
uv run python tools/compare_libraries.py --render
```

The first command rewrites `tools/comparison.json`, one process per library, side by side; JAX takes the longest, and MLX, whose calls are built and never evaluated, about 15 seconds. Its calls are traced rather than run, and those of the element types lowered too, since run eagerly each is compiled for its element types and shape; `--eager` runs them all, which takes several times as long and must give the same data, but for `power` with a 0-d integer exponent ([Other libraries: measured](internals/other-libraries.md#how-it-is-measured)). The second rewrites the generated part of the page from it, and needs no other library. `--check` measures again and compares with the file without writing it, as the `libraries` jobs of CI do, `--libraries torch,jax32` measures some libraries only, and `--check --only element-types` or `--only shapes` measures and compares one part of each library. `tests/test_comparison.py` fails when the page differs from the file.

Regenerate after changing the grid or an adapter (`tools/compare_libraries.py`, `tools/libraries.py`), and after raising a pin. Commit the file and the page together.

CI makes these checks on the pinned versions in the `libraries` jobs of `.github/workflows/ci.yml`, each on a runner of its own with only its libraries installed: the comparison of NumPy, array-api-strict, torch and MLX whole, the comparison of each JAX mode in two parts, its element types and its shapes, the tables of torch, of each JAX mode and of MLX, and the exceptions of the element-type rules of each. array-api-strict's tables and the exceptions of its element-type rules are checked the same way, as two steps of the light job below rather than two runners. Nothing of the rules can change JAX's element types: they are asked through `tools/generate_tables.py`, which reads only the registry of type codes, `_libraries/codes.py`. The shapes take their grid's reductions from the rules and name NumPy's refusals by them. On a pull request a check measures when the change touches a file it reads: the tools it runs, the pins, the file it compares with, `codes.py`, for the tables `_libraries/elements.py`, and the workflow. Otherwise it passes without measuring. A check that measures and passes keeps a marker in the Actions cache under a hash of those files, with all of `src/shaperules` for the checks that ask the rules and `_libraries/records.py` for the tables, and of the week; a run that finds the marker for its own state passes without measuring again. On main a check measures unless that state has passed on main in the same week, so a change to a rule measures the shapes again and not JAX's element types. One job, `plan`, decides this for every check, and for the property tests below, before any of them starts: only a check that must measure starts a job, so a pull request that touches none of these files starts none, and the summary of `plan` lists what each check does on the run and the key of its marker. The `plan` job lists what each check reads: add a file there when a tool starts to read it.

The exception each library raises, by rule and refusal kind, is generated from the same file. Write it again after the comparison, and check it against the libraries:

```sh
uv run python tools/generate_raises.py
.libraries/bin/python tools/check_raises.py
```

The first rewrites `src/shaperules/_libraries/raises.py`, and `tests/test_raises.py` fails when it differs from `tools/comparison.json`. Where one rule and kind raised several classes, the map names the narrowest class they all derive from, down to `Exception`; a class that is neither Python's nor NumPy's, such as JAX's `MLIRError`, must be named with its bases in the script's `OWN_CLASSES`. The first also reads each library's generated tables, for the refusals by the value of a Python number, so write it again after regenerating those too. The second makes every call of the grid that NumPy refuses on each library, relabels the rules' refusal by the map, and fails on any call where the library raises a class that is not the one named; `--types-only --library torch` checks the element-type rules of one library alone, each cell its tables refuse, by value too, as the `libraries (torch element-type exceptions)` job of CI, its two for JAX, `libraries (mlx element-type exceptions)` and a step of the light job for array-api-strict do. For JAX, torch, MLX and array-api-strict the refusal is the one its own profile gives, where that profile refuses the call, since the map of a library with a profile is keyed by the kind its rules give.

A library's profile, the decisions the rules make for it (`src/shaperules/_libraries/jax.py` for JAX, `torch.py` for torch, `mlx.py` for MLX, `array_api_strict.py` for array-api-strict), is written by hand and checked against the library on the same grid:

```sh
.libraries/bin/python tools/check_profile.py
```

It asks every call of the grid of the rules answering for the library, through `sr.library`'s facade, and of the library, every profile of `_dialect.MEASURED` side by side, JAX in both modes, torch, MLX and array-api-strict, and fails where the rules answer `Known` or `Refused` and the library does otherwise, printing the smallest call of each kind. A call whose refusal reads the values of an index array, which the rules never see, is counted as unseen. It also counts the calls each of the library's bug guards (`_dialect.JAX_BUGS`, `_dialect.TORCH_BUGS`, `_dialect.MLX_BUGS`, `_dialect.ARRAY_API_STRICT_BUGS`) keeps from its rule, and fails for a guard that keeps none: a new guard needs a call of the grid it keeps, and so does a new decision. `--library jax32` checks one profile, `--library` may be given several times, and JAX's rules are sharded across `--jobs` worker processes (defaulting to the CPU count). The `JAX (profile, jax32)`, `JAX (profile, jax64)` and `torch (profile)` jobs of CI run it when the `plan` job sees a change to what they read or no cached pass in the same week, each on a runner of its own with only its library installed. MLX's, `--library mlx`, takes about ten seconds on one process, and array-api-strict's, `--library array-api-strict`, about six; the light job, `MLX and array-api-strict (profiles, property tests, by-value tests)`, runs both, gated by the `plan` job in the same way, as steps beside each library's property tests and by-value tests and array-api-strict's tables and element-type exceptions: each check takes seconds there, less than a runner's install, so they share one runner and one place in the queue.

The shape property tests of `tests/test_shape_rules.py`, `tests/test_runs.py` and `tests/test_advanced_indexing.py` also run with JAX and torch as the oracle, in the `JAX (property tests, jax32)`, `JAX (property tests, jax64)` and `torch (property tests)` jobs of CI, each on a runner of its own, with 100 examples per rule and 30 for runs of axes. They ask the rules answering for the library, its profile and the rules it holds (`_dialect.MEASURED`), and skip a test that asks a rule the library does not hold. On a pull request they run when the change touches the package, those tests, `tests/conftest.py`, `tests/oracle.py`, `tools/libraries.py`, the pins, `pyproject.toml` or the workflow, and a state that has passed in the same week passes without running again; the `plan` job decides it, and a library whose tests need not run starts no job. `SHAPERULES_ORACLE=mlx` runs them with MLX as the oracle, its calls built and never evaluated, in about seven seconds at CI's budgets over four workers, and `SHAPERULES_ORACLE=array-api-strict` with array-api-strict, pure Python over NumPy, in about six, each as a step of the light job, decided by `plan` as the other libraries' are. To run them in the environment above, with `jax64` for JAX's other mode, `torch` for torch, `mlx` for MLX or `array-api-strict` for array-api-strict:

```sh
JAX_PLATFORMS=cpu SHAPERULES_ORACLE=jax32 SHAPERULES_EXAMPLES=100 SHAPERULES_RUN_EXAMPLES=30 .libraries/bin/python -m pytest -n auto --dist worksteal tests/test_shape_rules.py tests/test_runs.py tests/test_advanced_indexing.py
```

`tests/test_by_value.py` holds each library's Python numbers by value, 0-d operands and operators between the probes of its tables: every value is asked of the rules and made eagerly on the library. It takes its library from `SHAPERULES_ORACLE` too, and with none it is held against NumPy in the suite. CI runs it in its own `by-value` jobs, gated by `plan` on the dtype, dialect, gate and library modules alone so changes to shape rules skip it on pull requests and hit its cache on `main`; each JAX mode splits across two runners (`SHAPERULES_SHARD`) with `--dist loadgroup` so each ufunc's function and operator tests share a worker's in-process compilation cache. MLX's and array-api-strict's are steps of the light job, gated the same way, about seven and four seconds over four workers.

With JAX as the oracle the calls of the three shape files are traced, not run, since a call that is run is first compiled for its shapes: `_Jax.made` in `tools/libraries.py` traces the call, and makes it eagerly where tracing cannot answer, `repeat` by a list of counts and `tile` by a negative count. `SHAPERULES_ORACLE_EAGER=1` before the command runs every call, which takes those files several times as long, and the tests must pass either way. Tracing cannot see a refusal JAX makes only when it lowers or compiles a call, so the `JAX (property tests, eager, jax32)` and `JAX (property tests, eager, jax64)` jobs of `.github/workflows/libraries-weekly.yml` run the same command so once a week; run it so after changing `_Jax.made` or `_Jax.operand`. The calls of `tests/test_by_value.py` are run eagerly either way, and nearly all they take is XLA compiling a program for each new call; CI's `by-value` job sets `JAX_COMPILATION_CACHE_DIR` to a fresh directory, `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` and `XLA_FLAGS=--xla_backend_optimization_level=0`, so that its workers share what they compile and compile it faster ([Other libraries: measured](internals/other-libraries.md#jaxs-calls-are-traced)), and the same three before the command do so locally.

[Other libraries: measured](internals/other-libraries.md#the-swapped-property-tests) describes the swapped tests with any library, [the tracing of JAX's calls](internals/other-libraries.md#jaxs-calls-are-traced), and the weekly jobs that record the tests and run JAX's eagerly.

## Time the questions

```sh
uv run python tools/benchmark.py
```

prints the time of the questions a run-time client asks most, as the table in [Performance](internals/performance.md). Take it again after changing a rule that has a fast path.

## Build the documentation

The site is built with MkDocs, Material for MkDocs and mkdocstrings. They are in the `docs` dependency group.

```sh
uv run --group docs mkdocs serve
```

serves the site locally and rebuilds on change.

```sh
uv run --group docs mkdocs build --strict
```

builds it into `site/` the way CI does. `--strict` turns a broken link or a page missing from the navigation into a failure. The site is deployed to GitHub Pages by the `Docs` workflow on a push to `main`.

The site runs shaperules in the reader's browser, on Pyodide. Nothing is loaded until a reader runs an example or edits the "Ask a rule" widget; then Pyodide comes from a CDN, at the version pinned in `PYODIDE` at the top of `docs/javascripts/shaperules-live.js`, now 314.0.8. Change it there.

Mathematics is written as `$...$` in a line and `$$...$$` on a line of its own, read by `pymdownx.arithmatex`. KaTeX typesets it in the reader's browser, at the version pinned in `KATEX` at the top of `docs/javascripts/math.js`, now 0.19.1, and only a page that has some loads it. What a reader could type into Python or read back from shaperules stays code: a size as the library writes it, `(n+1)//2`, a shape, a condition as the library prints it, a call. What a page defines or reasons about is mathematics: its own quantities, inequalities and equations stated as mathematics, ranges of integers, orders of growth, the steps of a proof. In a formula `//` is written with floor brackets, $\lfloor (n+1)/2 \rfloor$. A `|` in inline maths in a table cell ends the cell: write `\mid` or `\lvert`.

`tools/docs_hooks.py` is an MkDocs hook, named by `hooks:` in `mkdocs.yml`. It zips `src/shaperules` into the built site as `assets/shaperules.zip`, which the browser unpacks, so a page runs the source it was built from and not the release on PyPI. It also shows every fence of Python that starts with `>>>` as a console session and colours the `Known`, `Refused` and `Unknown` of its output, fills in the answers of the widget and the table of one question asked of four libraries on the home page, so they show before Python loads, and replaces the counts a page quotes, written as `sr:` and a name in braces, with the numbers counted at build time.

`docs/javascripts/sr_live.py` is the Python the browser runs, and the hook imports the same file to compute those answers, so a page and its widget cannot disagree. Under `mkdocs serve` the hook imports `src` once, when the server starts: restart it after editing `src`, or the answers it fills in are the old ones.

The browser code has no automated test. Check it by hand in the served site: a Run control, the playground and the widget.

`docs/assets/hero.svg` is the README's image. Its lines must stay the same as the README's "The same session as text" block, which the tests run; no test compares the two, so change both together.

The API reference is generated from the docstrings, which are in Google style.

## Write examples that are tests

Every Python example in the README and the documentation is a doctest and is run by `uv run pytest`. To add one:

- Write it as a session inside a fenced `python` block: `>>>` lines, each followed by its exact output.
- Leave a blank line between the last line of output and the closing fence. Without it the fence is read as part of the expected output.
- Run the example and paste what it prints. Do not write an output from memory.
- All the examples of one file share one namespace, from top to bottom. Import `shaperules as sr` once near the top of the page.
- Show a symbolic shape with `sr.fmt_shape` or `sr.fmt`, or compare it with `==`. The `repr` of a formula is exact and hard to read.

This page follows the convention:

```python
>>> import shaperules as sr

>>> sr.fmt_shape(sr.matmul((2, "n"), ("n", "k")).value)
'(2, k)'

```

Long expected output can be wrapped at a space. Whitespace differences are ignored.

## Releasing

A release is a version on PyPI. It starts with a pushed tag and ends with an approval, and both are the maintainer's.

1. A pull request sets the version in `pyproject.toml`, the one place that holds it, and gives the version its section in `CHANGELOG.md` with the date. `shaperules.__version__` reads the installed package's metadata. `CHANGELOG.md` is written one line per paragraph and bullet, like every Markdown file (see [Writing style](#writing-style)): the section becomes the GitHub release's text, which shows every newline as a line break. `tests/test_release.py` fails on a wrapped line.
2. After the pull request is merged, the maintainer tags that commit `v<version>` and pushes the tag.
3. The tag starts [release.yml](https://github.com/sofeikov/shaperules/blob/main/.github/workflows/release.yml). It checks the tag against `pyproject.toml`, the commit against `main` and the changelog for the version's section (`tools/release_verify.py`), builds the wheel and the source distribution, installs the wheel alone on each supported Python with no NumPy present, and runs the test suite against the installed wheel.
4. The `pypi` job then waits for the maintainer's approval and uploads. A GitHub release follows, with the version's changelog section as its text.

No PyPI token exists. PyPI accepts an upload for shaperules only from that workflow in the `pypi` environment of this repository (trusted publishing), the environment accepts only `v*` tags and needs the approval, and a ruleset lets only the maintainer create a `v*` tag.

PyPI never accepts the same version twice. If a run fails before the upload, delete the tag, fix the problem on `main` and tag again. After the upload a fix is a new version.

The workflow also runs on pull requests that touch the package, without the last two jobs and with the wheel tested on the oldest Python only, so a wheel that does not build or install is caught before a tag exists.

## Repository layout

| Path | Holds |
|---|---|
| `src/shaperules/forms.py` | The three canonical forms and their arithmetic. |
| `src/shaperules/dims.py` | Sizes: integers, forms and `ANY`. Parsing, printing, arithmetic, comparisons. |
| `src/shaperules/outcome.py` | The three answers and `Refusal`. |
| `src/shaperules/facts.py` | `Facts`: the bounds a client states about names and runs, which every shape rule reads. |
| `src/shaperules/cases.py`, `src/shaperules/_cases.py` | The cases of an `Unknown`: the conditions and their builders, and what the rules use to write them. |
| `src/shaperules/_assemble.py` | Joining per-axis answers into the answer for a shape. |
| `src/shaperules/_runs.py` | Where an axis falls in a shape with a run of axes, and how axes are put into one. |
| `src/shaperules/_read.py` | The integer arguments of the rules, read as NumPy reads them: axes, counts, sizes and positions. |
| `src/shaperules/elementwise.py` | `broadcast`, `broadcast_pair`, `match_pair`, `matmul`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`. |
| `src/shaperules/products.py` | `dot`, `inner`, `outer`, `tensordot`, `vecdot`. |
| `src/shaperules/axes.py` | Reductions, running totals, transposes, `squeeze`, `expand_dims`. |
| `src/shaperules/reshaping.py` | `reshape`, `concatenate`, `stack` and the stacks built on `concatenate`. |
| `src/shaperules/functions.py` | `like`, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `partition`, `argpartition`, and the registry of found rules. |
| `src/shaperules/_find.py` | `find_rule`'s search: the probes, the fit and the hold. |
| `src/shaperules/_found.py` | The generated found rules for NumPy. |
| `tools/find_rules.py` | The generator of the found rules. |
| `src/shaperules/indexing.py` | `index`, `slice_length`, `IntArray`, `Mask`, `nonzero`, `flatnonzero`, `argwhere`. |
| `src/shaperules/layout.py` | Layouts: strides and offsets through the calls that make views, contiguity, `overlap` and `in_place`. |
| `src/shaperules/repairs.py` | `repairs`: the small edits after which a call is proven. |
| `src/shaperules/dtypes.py` | Promotion, casting, and the lookups into the tables. |
| `src/shaperules/_ask_numpy.py` | Asking an installed NumPy what a ufunc returns: the code behind `dtypes.ufunc_table`. |
| `src/shaperules/_tables.py` | The generated tables of NumPy's ufuncs, reductions and products. |
| `tools/generate_tables.py` | The generator of the tables. |
| `tools/libraries.py` | The adapters: what a NumPy call is in torch, JAX, array-api-strict and MLX. |
| `tools/compare_libraries.py`, `tools/comparison.json` | The comparison of NumPy with those libraries, and its data. |
| `tools/libraries-pinned.txt` | The versions the comparison was made with. |
| `src/shaperules/_libraries/` | The libraries the rules answer for: `records.py`, the decisions every library makes, `numpy.py`, NumPy's profile, `jax.py`, JAX's profile in its two modes (`JAX32`, `JAX64`), public as `sr.library("jax")` and `sr.library("jax", x64=True)`, `torch.py`, torch's profile, public as `sr.library("torch")`, `mlx.py`, MLX's, public as `sr.library("mlx")`, and `array_api_strict.py`, array-api-strict's, public as `sr.library("array-api-strict")`. `raises.py` is the exception each library raises, by rule and refusal kind, generated by `tools/generate_raises.py` from `tools/comparison.json`. `reduce_shape` reads its reductions, `index` its indexing, the axis rules their axes, `concatenate` its joins, the products theirs, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `clip` and `expand_dims` their functions, and `result_type` its promotion ([#51](https://github.com/sofeikov/shaperules/issues/51)). The rules of `dtypes` read the library's `ElementTypes`: `codes.py` is the one registry of type codes, `numpy_types.py` NumPy's generated types and `torch_types.py`, `jax32_types.py`, `jax64_types.py`, `mlx_types.py` and `array_api_strict_types.py` torch's, JAX's, MLX's and array-api-strict's, `generated.py` builds a record from such a file, and `elements.py` is `Library.dtypes`, the names `shaperules.dtypes` gives NumPy's, over a library's tables ([#52](https://github.com/sofeikov/shaperules/issues/52)). |
| `src/shaperules/_dialect.py` | `sr.library` and the `Dialect` that answers for one library; `JAX_BUGS`, the calls where JAX has a bug, which answer `Unknown`; `JAX_HELD` and `JAX_NOT_HELD`, the rules held for JAX and why two are not; `TORCH_BUGS`, `TORCH_HELD` and `TORCH_NOT_HELD`, the same for torch, `MLX_BUGS`, `MLX_HELD` and `MLX_NOT_HELD` for MLX, and `ARRAY_API_STRICT_BUGS`, `ARRAY_API_STRICT_HELD` and `ARRAY_API_STRICT_NOT_HELD` for array-api-strict; `MEASURED`, each JAX profile, torch's, MLX's and array-api-strict's with its bugs and rules held by the measurement's name; `_PROFILES`, what `sr.library` makes by name. |
| `src/shaperules/_raises.py` | The relabelling of a refusal's class by the library's map. |
| `tools/check_profile.py` | The rules answering for a library held against the library on the comparison's grid. |
| `tools/check_raises.py` | Each library's map of exceptions held against the library. |
| `tests/test_dialect.py`, `tests/test_jax.py`, `tests/test_torch.py`, `tests/test_mlx.py`, `tests/test_array_api_strict.py` | The facade, JAX's profile and bug guards, torch's profile, MLX's profile and bug guards, and array-api-strict's profile. |
| `tools/generate_raises.py`, `tests/test_raises.py` | The generator of each library's map of exceptions, and the map held against `tools/comparison.json` and the list of refusals. |
| `tests/test_comparison.py` | The measured page held against `tools/comparison.json`, and the data against the grid as written. |
| `src/shaperules/_context.py` | What a rule reads beyond its arguments: the facts it was given and, in `LIBRARY`, the library it answers for. |
| `tests/test_library.py` | NumPy's profile against the rules, the rules answering by any record a profile holds, the cases written without reading the library, and no library module importing the engine. |
| `src/shaperules/_fast.py` | The fast path for integer shapes. |
| `tools/benchmark.py` | The timings of [Performance](internals/performance.md). |
| `tests/test_fast_path.py` | The fast path against the general one. |
| `tools/golden.py`, `tests/test_golden.py` | The golden capture of every public rule's answers, and its test. |
| `tests/oracle.py` | The comparison of a rule's answer with the oracle library for every assignment: NumPy by default, or the one `SHAPERULES_ORACLE` names. Its `rules` are the rules answering for that library, so a swapped test asks JAX's rules and holds them against JAX; a rule the library does not hold skips its test, and `numpy_only` marks the tests of NumPy's own written answers. |
| `tests/test_shape_rules.py` | One property test per shape rule. |
| `tests/test_runs.py`, `tests/test_advanced_indexing.py` | The property tests of runs of axes, and of indexing by arrays and masks. |
| `tests/test_arguments.py` | Arguments NumPy refuses or reads another way, each held against NumPy's own call. |
| `tests/matrices.py`, `tests/test_argument_matrix.py`, `tests/test_fault_pairs.py` | Every spelling of every integer, axis and shape argument, and calls with two faults, held against NumPy's own call, with the families that fail today and their issues. |
| `tests/test_facts.py`, `tests/test_cases.py` | Facts and the cases of an `Unknown`, held against NumPy. |
| `tests/test_layout.py`, `tests/test_overlap.py`, `tests/test_in_place.py` | The layout rules, held against NumPy on views of one buffer. |
| `tests/deciding.py` | Deciding sets: the assignments on which agreeing with NumPy is agreeing everywhere. |
| `tests/test_deciding.py` | What `broadcast`, `index` and `reduce` compare, and their answers held on their deciding sets. |
| `tools/unreached_pieces.py` | The report of the pieces the sizes 0 to 3 never enter. |
| `tests/test_repairs.py` | Every repair made to real arrays and held against NumPy. |
| `tests/test_dims.py` | Property tests of the size algebra. |
| `tests/test_dtypes.py` | The exhaustive comparisons of element types. |
| `tests/test_by_value.py` | Python numbers by value against the library, between the probes of its tables: NumPy, or the one `SHAPERULES_ORACLE` names. |
| `tests/test_tables.py` | The shipped tables against the NumPy under test. |
| `tests/test_element_types.py` | The code registry, NumPy's generated element types and their proofs, and the rules over another library's types. |
| `tests/test_found.py` | The finder, the registry, and the shipped found rules against NumPy. |
| `tests/test_outcome.py` | The three answers, `unwrap` and `best`. |
| `tools/release_verify.py`, `tests/test_release.py` | The check a release makes of its tag, version and changelog, and its test. |
| `tools/markdown_lines.py`, `tests/test_markdown.py` | Every Markdown file one line per paragraph: the joiner and the test. |
| `tools/file_property_failures.py`, `tests/test_property_failures.py`, `.github/workflows/properties-nightly.yml` | Property-test failures CI finds filed as issues, the nightly run with new draws, and their test, which also holds `tests/conftest.py`'s shared example database ([When a property test fails](#when-a-property-test-fails)). |
| `docs/`, `mkdocs.yml` | This site. |
| `tools/docs_hooks.py` | The MkDocs hook: the source zipped into the site, console sessions, and the answers and counts the home page shows before Python loads. |
| `docs/javascripts/` | The live examples: `shaperules-live.js`, the Run control, the playground and the widget, and `sr_live.py`, the Python the browser and the hook both run. `math.js`, which typesets a page's mathematics with KaTeX. |
| `docs/stylesheets/` | The site's style. |
| `docs/assets/hero.svg` | The README's image, the same lines as its "The same session as text" block. |

## Add a shape rule

1. Write the rule in the module it belongs to. It takes shapes as `ShapeLike | str`, reads them with `as_shape`, and returns an `Outcome[Shape]`.
2. Answer `Known` or `Refused` only for what holds for every assignment of the names, with 0, 1 and equal names in mind. Answer `Unknown` otherwise, with a reason, and with a likely reading where there is one.
3. Give each new refusal a `kind` and the name of the exception NumPy raises.
4. Add a property test to `tests/test_shape_rules.py`, or `tests/test_runs.py` or `tests/test_advanced_indexing.py`, that asks the rule through `sr`, which there is `tests/oracle.py`'s `rules`, and passes its answer and the real call, written through `xp` and `empty` rather than `np`, to `check`. The oracle does the rest, and the same test runs with another library as the oracle under `SHAPERULES_ORACLE`.
5. Do a long run. Read every failure as a fact about NumPy first.
6. Export the rule from `shaperules/__init__.py` and add it to `Dialect` in `src/shaperules/_dialect.py` as a `staticmethod`: `tests/test_dialect.py` fails on a public rule the facade does not hold. Add it to the grids of `tools/golden.py` and write the capture again, and to the grid of `tools/compare_libraries.py`, so that its refusals are measured on the other libraries.
7. The rule answers for JAX only once its test passes with `SHAPERULES_ORACLE=jax32` and `jax64` and it is in `_dialect.JAX_HELD`, for torch once it passes with `SHAPERULES_ORACLE=torch` and is in `_dialect.TORCH_HELD`, and likewise for MLX and array-api-strict. Until then the property-test jobs of that library skip it, and the rule answers `Unknown` under it. CI runs those tests on the pull request; they are not run locally as a routine.
8. Document it in `docs/guide/shape-rules.md`, add its refusals to `docs/reference/refusals.md`, and add a line to `CHANGELOG.md`.

## Writing style

The documentation is plain and concrete. Say what a thing does and where its limits are. Use short declarative sentences. Define a term the first time it appears. Use a table only for facts that can be listed. Do not claim anything the code does not do. When unsure, read the code or run it.

Every Markdown file, the documentation pages, `README.md` and `CHANGELOG.md` alike, has each paragraph and each bullet on one line. Do not wrap prose at 80 columns or any other width; let the editor wrap it. Tables, fenced code and doctest output keep their own lines. `tests/test_markdown.py` fails on a wrapped line, and `python tools/markdown_lines.py FILE...` joins the lines of a wrapped file in place.
