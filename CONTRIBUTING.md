# Developing Pumita

Use CPython 3.12 x64 in a new virtual environment on Windows. The CPU
checks run offline after the pinned dependency installation.

```powershell
python -m pip install --only-binary=:all: --require-hashes -r requirements/pumita-build-win.lock
python -m pip check
python -m ruff check --isolated --select F,E9,I src/pumita (Get-ChildItem tests/test_pumita*.py).FullName
python -I scripts/check_pumita.py
```

The last command installs a wheel into a separate temporary environment,
checks its dependencies, runs the CPU tests and exercises the CLI. Keep
the [independent decoder](tests/reference/pumita/h64_oracle.py) separate
from production code. To test conversion from a source checkout, set
`PUMITA_TEST_CALDERA` to a matching fork and run the Pumita tests from
source. The isolated wheel deliberately clears that setting.

## Code and evidence

- Implement geometry, routing and activation semantics in an
  [adapter](docs/pumita-architecture.md). Exercise both a routed and an empty
  expert, incompatible data, interruption and resume. See the
  [CPU examples](docs/pumita-adapter-examples.md).
- Keep numerical changes separate from changes to scheduling or packaging.
  Supply a reference, a negative test and the revision used to compare results.
  See [publication receipts](docs/pumita-provenance.md).
- Build the HIP libraries from [native/hip](native/hip) using the
  [Windows build guide](docs/pumita-build.md). The kit and wheel must work
  without research directories. No user paths, private utilities, credentials,
  model files or local run logs belong in a product change.
- Run GPU tests locally with exclusive access. Record the SDK, hardware,
  device, revisions, artifact hashes, failures and skipped tests.
  [Validation](docs/pumita-validation.md) covers the paired checks.
  A synthetic round trip verifies plumbing only. Model quality and
  generation require separate evidence.

The local Git tag `archive/pumita-pre-cleanup-20261228` identifies the
pre-cleanup tree, including Vulkan, llama.cpp integrations, research
scripts, earlier models' tooling and historical measurements. Preserve
regression inputs and independent references when retiring code.

## Keep the guides reproducible

Use [the five user tasks](README.md#choose-a-task) as entry points. Keep
the compatibility table in sync with `src/pumita/runtime/catalog.py`.
[Check the source, ZIP and model-card block](docs/pumita-validation.md#check-the-distribution-guides)
when changing a command, model or artifact. Preserve the independent numerical
references and their fixtures. [Archive recovery](docs/legacy-experiments.md)
identifies the historical checkout for earlier experiments.
