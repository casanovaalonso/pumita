# Checking a Qwen4 BF16 corpus offline

From the repository root with Python 3.12, point --out at the directory
containing the three exported files. Both verification modes are read-only.

~~~powershell
python -IB experiments/trellis_hip/qwen_bf16_corpus.py --verify-export --out C:/data/corpus
python -EBs -m unittest discover -s tests -p test_qwen_bf16_corpus.py
~~~

## Portable identity check

The verify_export(path) function returns the pinned manifest as a dictionary.
A missing file raises OSError and a mismatch raises ValueError. The CLI
exits with a nonzero status on either error. This check uses the repository
and the Python standard library. It skips discovery of the local tokenizer.

| File | Windows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| manifest.json | | 1902 | fccb8115a1a92507c4cb08962dbe8c2886f642132b080803c701e39f0217d7aa |
| fit.i32 | 1024 | 1048576 | 72baeb4249e7df55d75b34ff83b7a588194a5cecc0431ae67e2e2217a621f90b |
| eval.i32 | 2048 | 2097152 | 46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84 |

Each independent window holds 256 little-endian signed int32 token IDs.
The hashes bind the order of every row. The original domain cycle is
English prose, English mathematics, code and Spanish prose. Evaluation
uses a previously reused development split.

The verifier checks the complete canonical manifest bytes before parsing.
Even a formatting change fails. This binds the recorded source and selection
hashes, exclusion counts, special-token flags, tokenizer name
Qwen4-35B-A3B-Q4_K_M.gguf and tokenizer DLL SHA-256
0b4fb32b3bd00de874ad4e7cd22a755b56b2f44261118ac71037c3dc91302ec1.
The export records neither a Hugging Face tokenizer revision nor a digest
of tokenizer.json. It cannot certify either, establish the original source
claims independently or grant redistribution rights.

## Historical reconstruction

~~~powershell
python -B experiments/trellis_hip/qwen_bf16_corpus.py --verify --source-build C:/historical/build --out C:/data/corpus
~~~

The optional --source-build selects the historical build tree independently of
the output directory; without it the repository build directory is used.
--verify-export does not use historical sources and rejects this option.
This requires the historical build tree with the six pinned inputs,
fit.txt and 2048 evaluation documents. It reconstructs the arrays, checks
source hashes, domain order and overlap exclusions, and compares parsed
metadata and payloads. If a local compatibility tokenizer is discovered,
it also re-encodes each source and checks the first 256 IDs and total length.
Pass --tokenizer PATH with --verify to require that comparison explicitly.
Without either verification flag the script creates a fresh export.
