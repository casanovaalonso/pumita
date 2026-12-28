# Publication provenance

New calibration and quantization receipts state `usage=experimental` by default.
Old receipts without a usage field remain readable as experimental. They cannot
be promoted merely by adding a label or a nonempty encoder name.

Use `pumita calibrate ... --publishable` and `pumita quantize ... --publishable`
to require publication receipts. Calibration must come from an adapter that
verifies checkpoint content, router order and captured teacher inputs. The
bundled Qwen4 adapter supplies these receipts from its verified inventory and
capture identity. The synthetic arrays and current Mistral Nano adapters do not
supply a verified router receipt and therefore cannot publish.

The Python adapter and encoder protocols are trusted implementation code.
Custom implementations must verify their own content before supplying receipts;
monkeypatching attributes or passing unrelated files is outside that trust
boundary. The CLI accepts only bundled readers and its selected HIP encoder.
Publication rehashes every Qwen checkpoint file, including config and index,
and rereads the capture payloads at each publication boundary rather than trusting
file stamps or a user-editable inventory cache. This adds full sequential reads
before and after encoding.

Publication records every checkpoint file hash, the verified router SHA256,
the capture identity, the pinned circular H64 table SHA256 and a versioned block
format. Quantization hashes the actual selected encoder binaries and HIP runtime.
Its encoder identity hashes those artifacts and the versioned LDLQ recipe. It
rechecks source and encoder receipts before writing the final manifest. A resume
must match the complete run fingerprint.

`pumita export` requires publication provenance and passes `--publishable` to
the companion converter. The Python exporter enforces the same default.
The converter imports Pumita in the same interpreter. For Qwen4 it checks
the pinned STQ3 base header (SHA-256 of the first 65,536 bytes is
`e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700`),
all router tensors and the hashes of the sections it copies.
For historical research use `pumita export ... --experimental` or
`export(..., experimental=True)`. This explicitly uses the legacy converter
path and does not claim publication verification. Recreate calibration and
quantization receipts to obtain a publishable artifact.

Receipts establish content identity and consistency, not authenticity or model
quality. They are not signatures. A malicious party who rewrites every receipt
and hash can create a different internally consistent artifact. External trust
requires retaining the original receipt or its fingerprint through a trusted
channel.

All artifact JSON input readers reject duplicate keys, `NaN`, infinities and
numeric literals such as `1e999` that overflow to infinity.
