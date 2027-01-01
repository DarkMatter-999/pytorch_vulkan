# Wrapper-first qualification and evidence preservation

Import `pytorch_vulkan` before any autograd execution in the process. Upstream
`torch` import without prior backward is allowed. Late wrapper import after CPU
backward remains an unsupported shared-engine initialization history; forwarding
APIs does not fix that engine limitation or disable autograd threading.

Python qualification uses an explicit entry point, without changing test order,
bodies, arguments or pytest exit status. Put the receipt-owned build first on the
import path (see [Execution environment](#execution-environment)), never an
ambient `build/`:

```sh
PYTHONPATH="$RECEIPT_BUILD:.:tests/python" .venv/bin/python tools/vulkan_wrapper_pytest.py -q -rs tests/python
```

The same driver is registered for the full Python CTest suite, supported-workload
and runtime-foundation tests, and runner conformance/stress/additional-device
tests. The standalone schema-2 integrity check, the shader validators and the
legacy schema-1 validator stay CPU-only and import-independent; strict offline
and live validation load upstream PyTorch and the backend wrapper and are
described below. The runner records `entry_point: wrapper-first` and retains its
separate `bootstrap_provenance` gate, ordinary timeout/cleanup,
skip/unavailability classification and all shader verification gates.

This guide describes evidence maintenance for PyTorch 2.4.0 on the executed
RADV Renoir environment. It is not a claim of CPU/CUDA parity, arbitrary-model
compatibility or whole-training acceptance.

## Authority split: schema-1 history versus schema-2 current selection

Three authorities stay distinct.

1. **Historical lineage (schema 1).** The original sidecar written by the legacy
   publisher, its git tree (commit `44d2e83`), the immutable historical coverage
   and model files, and the retained raw attempts. This is authenticated history. It
   never supports current qualification and cannot satisfy a schema-2 requirement.
2. **Current operator/MSE authority.** The validated epoch
   (`docs/vulkan_current_qualification.json`), its embedded build receipt, the
   evidence ledger and the manifest. All 90 public-MSE records in each of async
   and sync mode are resolved from the epoch itself, not copied.
3. **Current composed-model authority.** An immutable, receipt-bound model envelope
   under `docs/vulkan_model_qualification/<content-id>.json`, selected by the
   schema-2 pointer. It embeds the unchanged schema-1 combined model document (18
   records) and two per-mode capture receipts.

`docs/vulkan_bootstrap_provenance.json` is the active pointer. Schema 2 has the
exact top-level fields `schema_version`, `migration`, `current`, `selections` and
`publication_observations`. The validator dispatches on the file's schema version
and never silently upgrades a schema-1 document. Current release consumers
require schema 2 (`--require-schema 2`); a valid authentic schema-1 sidecar fails
that requirement, and a missing or stale schema-2 object is a failure, never a
skip and never a fall back to the historical model file.

The current scope is versioned (inventory version 1): nine composed-model scenarios
in each of two modes, i.e. 18 model records, plus 90 MSE records per mode (180
selections) taken from the current epoch. The nine scenario IDs are the sorted
lowercase `g3.*` keys `g3.mixed-down-up`, `g3.mixed-input-shared`,
`g3.mse-parameter-hvp`, `g3.mutation-down`, `g3.mutation-input`,
`g3.mutation-shared`, `g3.output-first`, `g3.sgd-none` and `g3.sgd-zero`, each with
a `.async` or `.sync` mode suffix. Nine is this version's coverage, not a ceiling
or an arbitrary-model compatibility claim. An inventory change needs an
explicitly reviewed new version, not a silent baseline update.

## Execution environment

Strict CPU validation, capture, preparation and installation need the
receipt-owned build first on the import path. Derive it from the current epoch's
embedded receipt, never from an assumed `build/`:

```sh
export PYTHONDONTWRITEBYTECODE=1
export VULKAN_EVIDENCE_RELEASE=1
export RECEIPT_BUILD="$(.venv/bin/python -c 'import json; from pathlib import Path; d=json.loads(Path("docs/vulkan_current_qualification.json").read_text()); p=Path(d["build_receipt"]["build_dir"]); assert p.is_absolute() and p.is_dir(); print(p)')"
export PYTHONPATH="$RECEIPT_BUILD:$PWD:$PWD/tests/python"
```

`VULKAN_EVIDENCE_RELEASE=1` makes every eligible-record selection fail closed on a
missing receipted artifact. Strict, capture and publication code sets it for its
own processes and restores the caller's environment.

## Validation levels and boundaries

Validation has three separate contracts. None replaces another.

1. **Standalone integrity**
   (`tools/validate_vulkan_bootstrap_provenance.py --require-schema 2`). CPU-only,
   no Torch, no backend, no `build` entry needed. It checks strict JSON structure
   (duplicate keys, nonfinite constants and unknown fields or versions are
   rejected), content IDs, raw hashes, the predecessor's git lineage, the
   divergence maps, the explicit capture-dependency map, the epoch/receipt/model
   cross-bindings and the actual 90 plus nine selected record digests per mode. It
   requires the receipt-owned extension and package artifacts to be present and to
   match: `artifact_unverified` is not a success here. Its result states the
   omissions explicitly: it does not probe installed PyTorch identity, the
   compiler/toolchain, dynamic dependencies, CPU numerical replay or live mode.
   It reuses the unchanged receipt validator only with `check_torch=False,
   check_external=False` (a labeled integrity-level call, never release
   qualification), checks the recorded package path and bytes separately, and
   imports only pure epoch constants and `compute_epoch_id`. It does not read the
   excluded raw attempts of the predecessor; it states that it checks committed
   facts only.
2. **Strict offline qualification**
   (`... --require-schema 2 --offline`, and the default of
   `tools/validate_vulkan_composed_matmul.py`). Runs standalone integrity first,
   then wrapper-first CPU replay: the raw epoch is loaded and the receipt is
   fully validated (`release=True`, default external identity checks) without any
   autograd, then `pytorch_vulkan` is imported and the loaded extension and
   package are verified against the receipt, and only then do the unchanged full
   epoch/history validation, the public manifest file validator
   (`tools.validate_vulkan_capabilities.validate`, including its manifest loader
   checks) and the combined 18-record model replay run. No Vulkan workload is
   executed. Because the receipt-owned extension and package artifacts are
   mandatory, a checkout without them fails; it does not receive a source-only
   success. This failure is distinct from missing git history, missing model
   evidence and numerical failure. The output labels `integrity`,
   `cpu_semantic` and `live` claims separately.
3. **Explicit live model qualification**
   (`tools/validate_vulkan_composed_matmul.py --live --mode {async,sync}`). A GPU
   gate: one process per mode, with `PYTORCH_VULKAN_ASYNC_EXECUTION` matching the
   mode (`1` for async, `0` for sync) and the receipt-owned build first on the
   import path. It checks the loaded runtime, extension, mode, device and driver
   against the current envelope and replays the same offline semantics. `--live`
   requires an explicit `--mode` and cannot be combined with `--coverage`.

Every path that may share a process with the wrapper registers it and runs the
loaded-artifact check before any CPU backward. Pure integrity and `--help` never
import Torch or the backend.

`tools/validate_vulkan_composed_matmul.py --coverage PATH` is an explicitly labeled,
CPU-only **historical** schema-1 replay (recorded HEAD, path and mode need not match
the host). It reports `integrity=not-checked` and never satisfies a current release
check. `--provenance PATH` selects an explicit candidate pointer view of
already-present immutable objects; it is mutually exclusive with `--coverage`.

## Publication observations versus current validation

The pointer's `publication_observations` records the raw SHA256 of the evidence
ledger (`docs/vulkan_evidence_ledger.json`) and the manifest
(`docs/vulkan_capabilities.json`) as they were when the candidate was prepared.
These are publication-time observations, not standing freshness pins:

- Prepare records the actual bytes; install verifies those snapshots and rechecks
  them under the lock immediately before pointer activation. A changed snapshot
  blocks publication; prepare a new candidate instead.
- Standing integrity validates only the observations' structure. A semantically
  valid regeneration of the ledger or manifest after publication leaves standing
  integrity and strict offline validation valid.
- Strict offline always reads the **current** ledger/history and manifest from
  their canonical paths and runs their full semantic validators. A forged manifest
  or an invalid current ledger fails offline even though integrity permits raw
  observation divergence. Observations never supply an alternative authority.
- Hard current bindings are different and remain required: epoch raw SHA256 and
  ID, receipt digest, model raw SHA256 and content ID, record selections, and the
  explicit capture-dependency map. The same rule applies to the divergence
  `after` map, which includes the release runner and the bootstrap checker: the
  `before` values are git-authenticated, the `after` values are publication-time
  observations, and a later runner/checker-only edit does not stale the evidence,
  while an actual measured dependency edit does.

## Missing git history

Authenticating the predecessor needs the original git objects: commit `44d2e83`
(the sidecar and its six control and six output files) and `90461da` (the version-1
inventory authority). If they are absent, for example in a shallow clone, the
failure is a distinct history-unavailable error whose message names the required
commits and says to fetch them or deepen the clone (for example `git fetch
--unshallow` or fetching those commits from the repository that holds them). It is
not tampering evidence, and no unauthenticated exported snapshot is accepted in its
place.

Tests that need the original objects fail explicitly when the objects are absent.
They never skip. Ordinary whole-directory test runs are therefore not
shallow-clone safe.

## Current commands (schema 2)

Everything here is CPU work except the two capture commands and the live checks,
which are separately authorized GPU gates (one at a time, async before sync). Writing
a command in this guide authorizes nothing.

Capture is model-only (the 90 MSE records per mode already live in the current
epoch and are not recaptured). Each mode is a fresh wrapper-first process with
the receipt-owned build first on `PYTHONPATH`. `$ASYNC_ATTEMPT` and
`$SYNC_ATTEMPT` are new absolute paths under an owned, git-excluded
`.superpowers` directory, never published docs. Run sync only after async
succeeds; a failed or partial attempt is retained and blocks the next mode and
publication; a source change needs a new generation, not a receipt edit:

```sh
PYTORCH_VULKAN_ASYNC_EXECUTION=1 .venv/bin/python "$PWD/tools/capture_vulkan_model_evidence.py" --epoch "$PWD/docs/vulkan_current_qualification.json" --mode async --device vk:0 --output "$ASYNC_ATTEMPT"
PYTORCH_VULKAN_ASYNC_EXECUTION=0 .venv/bin/python "$PWD/tools/capture_vulkan_model_evidence.py" --epoch "$PWD/docs/vulkan_current_qualification.json" --mode sync --device vk:0 --output "$SYNC_ATTEMPT"
```

Each attempt holds `models.json` and a success-only `receipt.json` that binds the
exact argv, working directory, interpreter, mode, requested async setting, epoch,
receipt digest, loaded package and extension, runtime identity, before and after
dependency hashes and the nine record digests. A receipt is written only after all
nine scenarios succeed and the final identity checks pass.

Preparation is read-only with respect to canonical evidence. It authenticates the
predecessor (raw attempts to sidecar to git), assembles the envelope, builds the
schema-2 pointer, runs strict offline validation and writes one candidate bundle to
a new excluded path. `$ORIGIN_COMMIT` is the full commit ID obtained by
resolving `44d2e83^{commit}` read-only, not a branch name or short ID. The
`--predecessor-*` arguments are the retained attempt directories named by the old
sidecar's two capture commands:

```sh
git rev-parse --verify 44d2e83^{commit}
.venv/bin/python tools/vulkan_bootstrap_replace.py prepare --async-attempt "$ASYNC_ATTEMPT" --sync-attempt "$SYNC_ATTEMPT" --predecessor-async "$PREDECESSOR_ASYNC" --predecessor-sync "$PREDECESSOR_SYNC" --origin-commit "$ORIGIN_COMMIT" --out "$CANDIDATE"
```

The candidate bundle (the pointer, the predecessor bytes in hex and the envelope)
is an excluded preparation artifact. It is not a fourth durable file. Load it into
a `BootstrapCandidate` and call `qualify_live` per mode in separate wrapper-first
processes for prepublication live checks instead of installing it early.

Installation needs the **measured** predecessor raw SHA256 (the SHA256 of the
current pointer bytes, saved before preparation), not a freshly computed hash of
whatever occupies the slot, and the same retained predecessor attempts. It needs a
separate publication approval:

```sh
.venv/bin/python tools/vulkan_bootstrap_replace.py install --candidate "$CANDIDATE" --expected-current-sha256 "$PREDECESSOR_SHA256" --predecessor-async "$PREDECESSOR_ASYNC" --predecessor-sync "$PREDECESSOR_SYNC"
```

After installation run, one at a time, the separate integrity and strict offline
checks and then both live modes, then the fresh-generation and evidence tests
(with the wrapper-first test driver for real CPU tests that replay autograd):

```sh
.venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --require-schema 2
.venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --require-schema 2 --offline
PYTORCH_VULKAN_ASYNC_EXECUTION=1 .venv/bin/python tools/validate_vulkan_composed_matmul.py --live --mode async
PYTORCH_VULKAN_ASYNC_EXECUTION=0 .venv/bin/python tools/validate_vulkan_composed_matmul.py --live --mode sync
PYTORCH_VULKAN_ASYNC_EXECUTION=1 .venv/bin/python tools/vulkan_wrapper_pytest.py -q -rs tests/python/test_vulkan_composed_generation.py
PYTORCH_VULKAN_ASYNC_EXECUTION=0 .venv/bin/python tools/vulkan_wrapper_pytest.py -q -rs tests/python/test_vulkan_composed_generation.py
PYTORCH_VULKAN_ASYNC_EXECUTION=1 .venv/bin/python tools/vulkan_wrapper_pytest.py -q tests/python/test_vulkan_composed_matmul_evidence.py
PYTORCH_VULKAN_ASYNC_EXECUTION=0 .venv/bin/python tools/vulkan_wrapper_pytest.py -q tests/python/test_vulkan_composed_matmul_evidence.py
```

Each command completes and succeeds before the next begins. A failure is not
release success: retain the evidence and STOP for human recovery review.

Measure the actual wall time of the strict offline command with a monotonic clock
and compare it with the runner's 300-second per-command budget. At 240 seconds or
more, STOP for an explicit gate-placement/budget decision; never silently raise a
timeout or bypass a replay.

The release runner places these distinct checks inside its existing gate names:
integrity in `bootstrap_provenance`, strict offline in `manifest` (replacing the
standalone capability and composed commands, since the wrapper-first offline command
supplies their complete semantics) and both live modes in `conformance`. A
runner example always passes the receipt-owned build, because the default
`ROOT/build` is wrong. The runner's CLI always enables a `cmake --build` gate that
can mutate the receipted directory, so use needs a separate human decision about
build/artifact safety and its broader GPU gates:

```sh
.venv/bin/python tools/run_vulkan_qualification.py --device vk:0 --build "$RECEIPT_BUILD" --output "$QUALIFICATION_REPORT"
```

## Durable write set, no-clobber rules and recovery

Installation writes exactly three durable output classes, the pointer last:

1. `docs/vulkan_bootstrap_archive/<raw-sha256>.json`: a new byte-exact archive of
   the predecessor sidecar, named by its raw SHA256.
2. `docs/vulkan_model_qualification/<content-id>.json`: the new immutable model
   envelope, named by its content ID.
3. `docs/vulkan_bootstrap_provenance.json`: replaced atomically, last.

The descriptor is embedded in the pointer, not a fourth file. Documentation and
implementation edits are separate, and the excluded preparation bundle and attempts
are not publication outputs. Every historical coverage and model file, the ledger,
the manifest, the current epoch and the prior epoch archive remain byte-identical
across the transaction.

The rules are exclusive creation with deterministic serialization and file and
directory fsync; an existing content-addressed file is reused only after exact byte
verification and a collision never overwrites; symlinks, traversal and unsafe
ancestors are rejected; the installer takes `docs/.vulkan_bootstrap_replace.lock`,
rechecks the expected predecessor SHA256, candidate bytes, hard bindings and the
ledger/manifest snapshots again immediately before the rename, and revalidates
after activation. On an ordinary failure it restores the old pointer only if the
active pointer is still exactly the installed bytes; it never clobbers another
writer. Immutable objects are kept for investigation.

This is a last-pointer activation protocol, not a crash-atomic multi-file
transaction, and it assumes a cooperating writer. A crash before the pointer rename
can leave unreferenced immutable files; a crash after it leaves the new, fully
referenced pointer. After any interruption, or if a stale lock remains
(`docs/.vulkan_bootstrap_replace.lock` or `docs/.vulkan-bootstrap-*` staging files),
a human inspects the lock, the archive, the model object and the current pointer
bytes. Do not delete a lock or retry blindly, and do not overwrite or adopt an
immutable object. Recovery is a human-approved forward corrected generation or an
exact expected-current-hash operation. Restoring the archived schema-1 predecessor
bytes is not restoration of current release readiness.

## Current status of the bootstrap blocker

The bootstrap stale-provenance blocker is **UNRESOLVED**. The committed pointer is
still the schema-1 sidecar. It is stale: its control and output hashes have not
matched since `44d2e83`, and the legacy validator fails with `stale bootstrap
source identity`. The schema-2 objects (archive, envelope, pointer) do not exist
yet, no model-only capture, prepare, install or live check has been executed, and
no evidence in this tree resolves the blocker. It is resolved only after the genuine
captures, guarded publication and the post-install gates above succeed, and then
the resolution names the actual receipts, gates and hardware.

Until then, these CPU selectors are expected to fail, and they must not be skipped,
weakened or redirected to historical data:

- The 38 composed-evidence tests that depend on the `document` fixture in
  `tests/python/test_vulkan_composed_matmul_evidence.py` error at fixture setup
  (`test_complete_offline`, `test_forgery`, `test_invalid_numbers`,
  `test_relocation`, `test_missing_and_conflicting_ids`, `test_strict_metadata`
  and `test_counter_only_model_materialization_forgery`, all parametrizations). The
  geometry test does not use that fixture.
- The five canonical presence tests in `tests/python/test_vulkan_wrapper_tooling.py`:
  `test_canonical_pointer_is_the_published_schema_2_current_pointer`,
  `test_canonical_pointer_references_a_present_immutable_model_envelope`,
  `test_canonical_predecessor_archive_is_present_and_raw_hash_addressed`,
  `test_canonical_pointer_passes_standing_integrity_and_resolves_the_active_model`
  and `test_canonical_historical_lineage_files_remain_present_beside_the_current_pointer`.
- The separately authorized GPU test
  `test_fresh_composed_manifest_and_model_generation` also selects the active model;
  its prior status was not observed and no baseline GPU run was made to learn it.

Separately, three legacy tests fail on source-identity mismatches inherited from
earlier work, not introduced by this migration:
`test_artifact_transition_publication_cpu_replay_fixture[pre-transition]`,
`test_artifact_transition_publication_cpu_replay_fixture[post-transition]` and
`test_fresh_baseline_epoch_publishes_cpu_fixture_with_new_measurements`. Synthetic
fixture successes are not substitutes for these canonical integration checks.
Consequently an intermediate commit before the genuine captures and publication is
not fully green: whole-directory `python_suite` coverage includes these tests.
Targeted fixture or CPU-suite success is not whole-suite success.

The runtime of strict offline validation against the 300-second command budget is
unmeasured: no complete schema-2 candidate exists, and no synthetic timing is
reported as real. Runner acceptance stays conditional on that measurement.

### MNIST consequences and hold

Changing the bootstrap validator and runner controls makes the MNIST training
evidence source provenance stale: its validator's source pin covers
`tools/validate_vulkan_bootstrap_provenance.py`, `tools/run_vulkan_qualification.py`
and `tests/python/test_vulkan_qualification.py`. This work does not recapture,
relabel or re-pin any MNIST record, does not run MNIST or full composed
qualification, and does not claim MNIST readiness. The independent nested-process
ownership hold remains in force. The nine-model capture is not MNIST acceptance or
whole-training proof.

Open item needing a human decision before any MNIST run:
`_validate_conformance_skip` in `tools/run_mnist_training_qualification.py`
expects the old four-command conformance inventory, while the runner now emits six
(the four historical commands plus the async and sync live commands). A real runner
report would be rejected by that validator. It is not changed here.

### Unsupported contracts remain visible

Schema 2 neither fixes nor masks existing compatibility gaps. In particular
`aten::any.all_out` remains a dependency gap for nontrivial `cumprod` backward and
for the zero-product second reverse. Higher-order, forward-mode and transform
support are not inferred from the first-backward model evidence.

## Historical schema-1 publication contracts (refused against schema 2)

Everything below is the **historical** schema-1 procedure, retained for audit and for
the narrow contracts of the legacy publisher. It is not an alternative path to a
current release. Every legacy write entrance (`--publish`, `--archive-baseline`,
`--artifact-transition`, `--baseline-migration`) refuses to run against an active
schema-2 pointer ("schema-2 bootstrap authority forbids legacy
publication/archive/transitions"), and the strict `--require-schema` and
`--offline` options cannot be combined with them. The schema-1 sidecar and historical
coverage and model files are never rewritten by the current procedure.

### Historical evidence versus current qualification

Before replacing published evidence, preserve complete published files byte-for-byte
in an immutable excluded archive, with file SHA256/size and canonical record-payload
SHA256s. Historical capture identities are not rewritten. Unaffected operator,
Linear, general-matmul sync, workload and numerical MSE payloads must remain exact.
Source-bound public-MSE and connected-model records require fresh execution when
their dependencies change; never rebind an old receipt to new source hashes.
Raw captures alone do not establish current-source qualification.

### Capture and guarded publication (schema 1)

After independent tooling review and capture authorization, run each capture in
a fresh bounded owned process, async first and sync only on success. Use an
absolute, unique git-excluded `.superpowers` attempt path, never published docs.
The command contract is exact (including argument order):

```sh
PYTORCH_VULKAN_ASYNC_EXECUTION=1 PYTHONPATH=.:build:tests/python .venv/bin/python tools/capture_vulkan_composed_evidence.py --mode async --device vk:0 --output "$ASYNC_ATTEMPT"
PYTORCH_VULKAN_ASYNC_EXECUTION=0 PYTHONPATH=.:build:tests/python .venv/bin/python tools/capture_vulkan_composed_evidence.py --mode sync --device vk:0 --output "$SYNC_ATTEMPT"
```

The recorder bootstraps before importing capture/reference helpers and uses their
existing public MSE/model interfaces. A receipt is written only after both capture
functions succeed. Partial attempts are retained as failures, not adopted. Actual
driver and recorder sources are part of the complete semantic dependency maps.
Receipts must match the actual commands, source inventory and loaded extension;
renaming the recorder invalidates prior receipts for current-source publication.
Do not change record schemas, identities or semantic assertions to admit stale
evidence.

Publication is a separate CPU-only step with exclusive writer ownership:

```sh
PYTHONPATH=.:build:tests/python .venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --publish --async-attempt "$ASYNC_ATTEMPT" --sync-attempt "$SYNC_ATTEMPT" --archive "$IMMUTABLE_ARCHIVE"
.venv/bin/python tools/validate_vulkan_bootstrap_provenance.py
```

CPU-only publication is **not import-independent**: `--publish` uses the existing
capability generator and shared conformance/graph validators, which load upstream
PyTorch and the backend wrapper from `build`. The production generator imports
the wrapper before publication's CPU reference reverse validation. This import
registers the backend but does not execute a GPU workload; publication performs
CPU validation of existing captures, not recapture or GPU qualification.

The standalone provenance command (without `--publish`) remains independent of
upstream/backend imports and needs no `build` entry in `PYTHONPATH`. A missing or
stale sidecar must fail normally, not with a runtime module-import error. Keep
this standalone boundary separate from publication's shared graph-validation
runtime prerequisite; do not change numerical helpers or historical identities
to pretend publication has no runtime dependency.

It verifies receipts, exact inventories, archive hashes/payloads, unchanged
measurements beyond approved provenance, existing semantic validators, and the
complete candidate before publication. Unexpected numerical/counter/route/hardware
changes require investigation. Replacements roll back on Python exceptions;
multi-file replacement is **not crash-atomic**. Keep the immutable archive for
interruption recovery; do not publish concurrently.

#### Explicit transfer artifact transition

Without an explicit transition, publication still rejects a changed extension SHA.
The contiguous same-dtype Bool transfer change can be published only with a
separately approved JSON input, retained under `.superpowers`, passed by adding
`--artifact-transition "$APPROVED_TRANSITION"` to the publication command above.
This is not a default bypass or permission to alter numerical evidence. Obtain
tooling review before fresh captures; old receipts become stale when capture-control
sources change. Construct the transition from the immutable baseline and the
**actual completed** async/sync receipts, never from invented future identities.

The input has exactly these fields:

```json
{
  "schema_version": 1,
  "kind": "contiguous-bool-transfer",
  "baseline_manifest_sha256": "SHA256 of exact archived manifest.json bytes",
  "old_extension_sha256": "extension SHA in all 198 archived MSE/model records",
  "new_extension": {"path": "absolute actual extension path", "sha256": "actual binary SHA256"},
  "source_delta": {"src/vulkan_transfer.cpp": {"before": "archived source SHA256", "after": "current source SHA256"}},
  "receipt_sha256": {"async": "SHA256 of raw async receipt.json", "sync": "SHA256 of raw sync receipt.json"},
  "capture_source_identity": {"each of the six capture-control paths": "current SHA256, matching both receipts"}
}
```

This is a descriptive template, not executable evidence; every hash must be a
64-character lowercase hexadecimal value. Capture-control paths are exactly
`IDENTITY_PATHS` in `tools/validate_vulkan_bootstrap_provenance.py`. The input binds
their current contents, including the reviewed publication policy, separately
from the semantic source maps in the captured records.

The guard authenticates the baseline manifest/files/per-record payloads against
unchanged published bytes, rereads both complete receipts and outputs, checks the
actual current extension, and requires exactly the one approved transfer source
delta in every MSE/model map. All other mapped source hashes must match actual
source. Both modes must use the same artifact and runtime identity except mode.
Only the verified old-to-new extension SHA pair is exempted from measurement
preservation; driver, instance, hardware, device/API/reference/mode, numerical
values, gradients, routes and counters must remain unchanged. Other source changes
or changed measurements require a separate design/investigation, not a broader
allowlist. The guard rechecks the input/baseline/receipts/sources before staging.

The 90 async MSE, 90 sync MSE and 18 connected-model active records are replaced
only by genuine new captures. All historical archive bytes and metadata remain
intact, and unrelated vector/general-matmul/Linear/workload payloads stay exact. No capture helper,
historical source map or binary identity is rehashed to make old execution current.
Temporary CPU test fixtures exercising publication are not GPU capture receipts.

`docs/vulkan_bootstrap_provenance.json` is generated only by actual two-mode
capture publication. Schema 1 binds the exact wrapper-first entry point, modes,
executed commands, driver/recorder/init/CMake/runner/validator hashes, loaded
extension identity, record IDs and published output hashes. It does not hash its
own payload. Missing, stale or wrong-entrypoint provenance fails independently of
the strict semantic evidence validators; neither gate replaces the other.
When an artifact transition is used, schema 1 additionally retains the exact
`artifact_transition` document in the sidecar for audit. Its current controls,
extension and receipt hashes/commands are checked independently; retain the raw
excluded attempts and approval input. Ordinary schema-1 sidecars without a
transition retain their original validation contract.

After publication, run CPU evidence checks before fresh composed-generation checks
in one wrapper-first process. The fresh-generation entry point is
`tests/python/test_vulkan_composed_generation.py`; it executes Vulkan captures,
unlike offline CPU replay. Then run complete async qualification and, only on
success, sync qualification. Use the authenticated complete shader profile from
[shader-toolchain.md](shader-toolchain.md); profile identity does not relabel old
capture hashes or establish GPU execution.

#### Fresh baseline epoch

Use a `fresh-baseline-epoch` only when multiple semantic source changes are
present or historical measurement preservation has not been demonstrated. This
is an explicit new epoch with `measurement_policy: not-preserved-new-epoch`;
the predecessor remains byte-exact and visible, but no equality with its values
or counters is claimed. It is not a counter waiver: new captures must still pass
CPU/Vulkan parity, layouts, routes, gradients, finite-difference checks and all
existing counter minima. It cannot be combined with `--artifact-transition`.

First create a new immutable CPU archive of the current published outputs and
sidecar. The destination must be absolute, new, git-ignored and under
`.superpowers`; do not reuse or modify an older archive:

```sh
PYTHONPATH=.:build:tests/python .venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --archive-baseline "$ARCHIVE"
```

After tooling review and capture authorization, capture both modes using the
standard commands above (async first; sync only after async succeeds). Retain
the approved migration JSON and attempts under `.superpowers`. It binds the
exact predecessor sidecar/manifest/output/source identities, all six approved
semantic source deltas, the exact approved control deltas, current extension,
and both actual receipt hashes. Do not fill receipt hashes until capture
completes. Publish only with the explicit input:

```sh
PYTHONPATH=.:build:tests/python .venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --publish --async-attempt "$ASYNC_ATTEMPT" --sync-attempt "$SYNC_ATTEMPT" --archive "$ARCHIVE" --baseline-migration "$APPROVED_MIGRATION"
```

This intentionally replaces the source-bound MSE and connected-model records
with fresh attempts without calling historical measurement preservation. The
new epoch still runs every ordinary semantic validator, retains unaffected
coverage exactly, authenticates both receipts and record inventories, and
rechecks the migration guard before staging. The old archive and sidecar remain
untouched; publication is separate and requires its own approval.
