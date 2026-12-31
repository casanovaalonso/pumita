# Paired Windows release candidate

Use the tag `pumita-2026.12-rc1` in **both** repositories. This candidate
adds startup checks for one RX 9070 XT and strict expert placement. The
existing model bytes, quantization and download revisions stay unchanged.
Hardware acceptance is pending. The published speed and quality numbers
come from earlier builds.

| Component | Pinned source or file | Purpose |
| --- | --- | --- |
| [Pumita](https://github.com/casanovaalonso/pumita/tree/pumita-2026.12-rc1) | `pumita-2026.12-rc1` | Build recipe, H64 table, launcher |
| [Caldera](https://github.com/casanovaalonso/caldera/tree/f203f33090ea0073f5efa864abf92fcc623bd7fd) | `f203f33090ea0073f5efa864abf92fcc623bd7fd` | Reader, server and CPU checks |
| [Rebuilt models](qwen4-mtp.md#download-one-pair) | `mtp/Pumita-<version>-official-MTP.basalt` | Choose 2.25 or 2.75, verify SHA-256 |
| [Optional bank](qwen4-mtp.md#verify-and-start-chat) | `mtp/cal.bin` | Calibrated MTP only |

## Install and verify

1. Follow [Prepare the build](qwen4-amd-windows.md#prepare-the-build) in
   an empty directory. Use Python 3.12 x64, ROCm 7.2.1 and a dedicated
   Caldera checkout. Set both prefill switches to `$true`. Record both
   `git rev-parse HEAD` values, `h64-config.json` and `h64-build.json`.
   Rebuild after switching source revisions.
2. Select [one rebuilt pack](qwen4-mtp.md#download-one-pair). The
   original root model is a different file with a different checksum.
3. For 2.75, follow [Launch](qwen4-d275.md#launch). Try `--check-files`
   first, then `--check-only` on its own. If either fails, fix the
   reported mismatch or memory pressure before starting the server.
   Only this launcher monitors GPU identity and system memory.
   For 2.25 use the [manual short launch](qwen4-mtp.md#verify-and-start-chat).
4. On both paths, keep `--require-full-experts --expert-cache auto
   --adapt-every 0 --adapt-swaps 0` together. Check the engine log after
   the first load for `10240/10240 unique expert slots populated on GPU 0`.
   A strict load fails if the budget or the device slot map is incomplete.
   This checks logical placement. Physical paging and output quality
   need independent checks.

## Acceptance checks

- Run [Pumita's CPU suites](../.github/workflows/h64-cpu.yml) and
  `python -EBs results/qwen4-caldera/replay_report.py`. Replay checks
  the stored timing summaries, token hashes and stops.
- Build the reader with neither prefill switch, each alone, then both.
  Check the two recorded booleans, the output of `basalt.exe --list-flags`
  and all six CTest entries in `Testing/Temporary/LastTest.log` for
  each build. The Windows [workflow](https://github.com/casanovaalonso/caldera/blob/f203f33090ea0073f5efa864abf92fcc623bd7fd/.github/workflows/ci.yml)
  builds GPU parity targets. Execute them separately on a Radeon.
- Test on the target GPU before promotion. Capture driver, free RAM,
  commit headroom, dedicated VRAM, first-token latency and the load log.
  Compare greedy IDs and stop reasons on matching files, prompts and
  decoders against the previous pair. Preserve every mismatch.
  Use the [quality protocol](qwen4-results.md#quality) for claims about
  KL, perplexity, HumanEval or the MMLU subset.
- Exercise multiple turns, abort a stream during prefill and generation,
  and verify a follow-up on the same server. Stop with Ctrl+C, confirm
  the child exits, restart on the same port and repeat a fresh conversation.
  Repeat after a reboot. Synthetic HTTP testing covers server lifecycle
  only. A successful file check or a ready port cannot establish inference.

## Roll back

Stop the server. In separate clean checkouts use Pumita
[327e0e6](https://github.com/casanovaalonso/pumita/tree/327e0e65a76279458ae7b07bb6c7f5e04cdea054)
with Caldera [92ca8fc](https://github.com/casanovaalonso/caldera/tree/92ca8fc9fff9bc023fd344543b47ebbe6ab5a409).
Build in a fresh directory using that pair's guide and reuse the verified
model files. That pair lacks strict placement. Check the load log before
comparing results.
