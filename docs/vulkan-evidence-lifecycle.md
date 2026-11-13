# Capability evidence lifecycle

Capability publication distinguishes three things that used to be one check.

1. **Historical evidence** — authentic, immutable records in
   `docs/vulkan_coverage.json`, `docs/vulkan_general_matmul_sync_coverage.json` and
   `docs/vulkan_mse_sync_coverage.json`. Never edited, refreshed or rebound.
2. **Current qualification** — records recaptured against the current source and a
   receipt-owned build, stored in `docs/vulkan_current_qualification.json` (one
   *epoch*).
3. **Publication** — `docs/vulkan_capabilities.json` cites only eligible epoch
   records (`evidence_epoch`, per-entry `evidence_basis` and `evidence_modes`).

A historical success is never proof that changed code is qualified.

## Historical ledger

`docs/vulkan_evidence_ledger.json` holds every historical record's canonical payload
digest, the group's `capture_head` (informational only) and, for pinned families
(g1, g2, MSE), a verified `source_snapshot_commit`: a git commit whose files hash to
exactly the embedded pins. The recorded checkout HEAD is *not* necessarily such a
tree (the MSE records name `eba81ba` but match `fff0ed9`+).

`tools/vulkan_evidence_ledger.py verify` fails closed on a tampered, added, removed or
unauthenticated record, a missing snapshot commit, or a changed historical file. It
exports each snapshot into an isolated directory and runs the snapshot's **own**
validator against the unmodified records (`python -I`), so old pins are never compared
with the live tree and no old hash is waived. Identity-absent history (legacy
conformance, stock-Linear routes, reductions, four non-composed sync MSE loss records)
is authenticated as bytes with a git origin commit; no capture metadata is invented.
Semantic replay requires the recorded PyTorch reference (2.4.0,
`e4ee3be4063b7c430974252fdf7db42273388d86`); under another Torch the ledger refuses
rather than silently skipping.

The ledger is append-only history. A future intentional oracle change starts a new
epoch; old records stay authentic through their snapshot.

## Build receipt

`tools/vulkan_build_receipt.py` configures and builds in a brand-new directory under
`tmp/receipt-builds/` (existing or unknown directories never earn a receipt), builds
only `pytorch_vulkan_python`, requires exactly one extension output, and requires the
build closure (`src/**`, `python/**`, `CMakeLists.txt`, shader generators/verifiers and
the receipt tooling) to hash identically before and after. The receipt binds the
resolved cache options, toolchain, Torch version/revision/libraries/headers, the
extension and its dynamic dependencies. Trust boundary: stale or foreign binaries and
mutation between build, capture and publication are detected; coordinated rewriting of
evidence, ledger and receipt is not (git history and human review are the backstop).

## Capture and epoch

Capture each mode in its own fresh process with the receipt-owned build directory first
on `PYTHONPATH`:

```sh
PYTORCH_VULKAN_ASYNC_EXECUTION=1 PYTHONPATH=$BUILD:.:tests/python .venv/bin/python tools/capture_vulkan_epoch.py --mode async --receipt $RECEIPT --out $ASYNC
PYTORCH_VULKAN_ASYNC_EXECUTION=0 PYTHONPATH=$BUILD:.:tests/python .venv/bin/python tools/capture_vulkan_epoch.py --mode sync  --receipt $RECEIPT --out $SYNC
```

For an initial installation only, `tools/vulkan_epoch.py assemble` accepts those
receipt/bundle arguments and refuses an existing current epoch. Replacement is a
separate, explicitly approved operation; never remove the current epoch to evade
that guard. Before capture/replacement, save the current raw bytes and SHA256 as
the reviewed baseline, and keep the historical files/ledger immutable. After fresh
captures against final controls, with the receipt-owned build first on `PYTHONPATH`:

```sh
PYTHONPATH=$BUILD:.:tests/python .venv/bin/python tools/vulkan_epoch_replace.py prepare --receipt $RECEIPT --async-bundle $ASYNC --sync-bundle $SYNC --out $CANDIDATE
PYTHONPATH=$BUILD:.:tests/python .venv/bin/python tools/vulkan_epoch_replace.py install --candidate $CANDIDATE --expected-current-sha256 $BASELINE_SHA256 --archive-dir docs/vulkan_epoch_archive
```

`$CANDIDATE` must be a new path outside the current slot and archive subtree.
Preparation performs full production release/history validation before an exclusive
write. Installation requires the **saved baseline** SHA256, not a freshly substituted
hash of whatever currently occupies the slot. It coordinates cooperating Linux
writers with a lock, rejects symlinks/stale bytes, and exclusively archives the exact
old bytes as `docs/vulkan_epoch_archive/<old-epoch-id>-<old-raw-sha256>.json` before
atomically replacing and validating the current slot. Archive collisions, existing
locks and cleanup failures require human review; do not overwrite/adopt an archive
or blindly retry. After interruption, inspect the lock, archive and current bytes.
This preserves a prior copy, not hostile-writer CAS or cross-file crash atomicity.
Revalidate release and each live mode, then validate in-memory publication before
writing the deterministic manifest through its Python API; the generator CLI is
not a read-only check. No archive or historical record becomes fresh evidence by
being copied or rebound.

The runner rejects any imported extension that is not exactly the receipted output,
gates every family on an exact case-name match with the ledger inventory (missing,
unexpected or multiply produced names fail), and re-hashes the closure and capture
controls at the end. Required modes: g1, conformance (331), stock-Linear routes (84)
and reductions (94) async; g2 (218) and MSE (90) async and sync. Execution counters are
validated per record and may differ from history; the immutable semantic fields
(schema, dtypes, ranks, shapes, operands, output dtype/rank, gradients, parity, primary
input, reverse-autograd) must equal history, so a recapture cannot narrow scope.

A record is eligible only if the whole epoch validates (`tools/vulkan_epoch.py
validate [--release]`). Any dependency change makes it stale; the failure names the
changed paths and the recapture steps. Nothing is demoted automatically. All 94
async reduction records are validated and retained. The 2026-11-13 promotion stage
publishes only 48 schema-scoped witnesses: 15 `aten::max.default`, 15
`aten::min.default`, and 18 `aten::prod.default`, with async-only evidence basis.
The other 46 remain excluded from eligibility and basis: product out/named routes
(6), `isnan`/`masked_fill_.Tensor`/`cumprod`/`flip`/`nonzero` (24), and additive
`sum.default`/`eq.Tensor_out`/`eq.Scalar_out`/`div.Tensor` cases (16). Existing
support from other families is neither erased nor broadened. Historical
`publication` labels remain immutable payload facts; neither those labels nor the
complete descriptor/capture registries are publication switches. Strict CPU recipe
validation authenticates metadata, first-gradient facts and control-transfer accounting; it is not fresh
Vulkan numerical execution. Requested product first-gradient graph preservation
does not qualify second reverse (`aten::any.all_out` remains a dependency gap),
forward AD or transforms. Unsafe training-recording control reads remain rejected;
this stage makes no whole-training claim.

Offline validation (what generation uses) claims "captured in mode M on environment E
at epoch X"; it never claims a live device probe, and its summary reports the artifact
as `verified` or `artifact_unverified`. `VULKAN_EVIDENCE_RELEASE=1` makes the artifact
check fail closed when the receipted extension is absent. Explicit live qualification
runs once per mode in its own process (receipt-owned build first on `PYTHONPATH`, the
matching `PYTORCH_VULKAN_ASYNC_EXECUTION`):

```sh
tools/vulkan_epoch.py validate --live-mode async
tools/vulkan_epoch.py validate --live-mode sync
```

Publication fails closed: without an epoch there is no fallback to historical records
(`legacy_evidence=True` / `legacy=True` exist only for synthetic fixture roots and are
never used by the generator or validator CLIs). Eligibility is re-derived whenever any
live input changes (closure, controls, history, artifact, Torch libraries); it is never
cached on the epoch file alone. Every record that carries a runtime identity must equal
its bundle's measured build, device and mode, and the bundle environment must equal that
runtime, so an async record cannot be published as sync evidence. Execution counters of
every record are validated (non-negative integers, no CPU fallback), and the matrix graph
records are checked with the strict graph-autograd contract. The evidence basis groups
cases by family and identical mode set, so no case is credited with a mode it lacks.

The receipt also re-validates external identities on every check: the compiler, Python
and shader tools (the ones the CMake cache configured), Torch libraries and headers, the
configured ABI flag and Torch location, and the extension's dynamic dependencies; these
are sampled before and after the build as well.

## Pinned files

The oracle/control files pinned by g1/g2/MSE records and listed in
`tools/vulkan_evidence_common.py` (`family_controls`) must not be edited after an epoch
capture without recapturing. Changing the receipt or capture tooling likewise starts a
new epoch.

## Known open items

- `docs/vulkan_bootstrap_provenance.json` has been stale since `44d2e83` (control files
  and output hashes). It remains an explicit release blocker pending an authenticated
  migration; this lifecycle does not rewrite it.
- Records from earlier sync and async captures remain lineage only; legacy sync files
  are never current evidence.
- Support for a different PyTorch revision needs a provisioned matching reference
  environment.
