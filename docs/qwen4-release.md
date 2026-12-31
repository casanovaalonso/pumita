# Paired Windows release candidate

Use the tag `pumita-2026.12-rc1` in **both** repositories. This candidate
adds startup checks for one RX 9070 XT and strict expert placement. The
existing model bytes, quantization and download revisions stay unchanged.
Hardware acceptance is pending. The published speed and quality numbers
come from earlier builds.

| Component | Pinned source or file | Purpose |
| --- | --- | --- |
| [Pumita](https://github.com/casanovaalonso/pumita/tree/pumita-2026.12-rc1) | `pumita-2026.12-rc1` | Build recipe, H64 table, launcher |
| [Caldera](https://github.com/casanovaalonso/caldera/tree/8bfb544a6e839de7e000ea7e7fa8b2d4e48ed3a9) | `8bfb544a6e839de7e000ea7e7fa8b2d4e48ed3a9` | Reader, server and CPU checks |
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

## Evidence for this candidate

| Check | Result | Scope |
| --- | --- | --- |
| Pumita CPU | 233 passed, 2 skipped locally | Private traces absent and Windows symlink creation unavailable |
| Reader builds | All four combinations passed six CPU tests each | Local Windows x64, gfx1201, HIP 7.2.1, incremental reconfiguration after a clean build |
| Reader startup | Five GPU plans accepted, three incompatible combinations rejected | Four existing 2.75 profiles and the manual 2.25 DFlash2 configuration, without loading model weights |
| File checks | Verified both rebuilt model hashes, the profile and calibrated bank | The 2.75 launcher also checked the binary and HIP libraries |
| HIP kernels | H64 table and grouped tests passed on RX 9070 XT | Both prefill paths enabled |
| Real expert expansion | 24 uniform and 240 mixed-pack experts matched bit for bit | 75,497,472 and 754,974,720 FP16 values respectively, including 80 experts from each mixed-pack tier |
| Server lifecycle | 720 replies over three processes, plus a separate 192 replies and 18 recovered disconnects | Loopback HTTP with simulated generation |

The supervised 2.75 plain profile correctly refused a start with
18,981 MiB of commit headroom. It requires 21,760 MiB. This leaves real
model loading, expert-slot readback, sustained inference and recovery
after a reboot open. A passing CPU suite or a GPU plan cannot close them.

## Acceptance checks

- Run [Pumita's CPU suites](../.github/workflows/h64-cpu.yml) and
  `python -EBs results/qwen4-caldera/replay_report.py`. Replay checks
  the stored timing summaries, token hashes and stops.
- Build the reader with neither prefill switch, each alone, then both.
  Check the two recorded booleans, the output of `basalt.exe --list-flags`
  and all six CTest entries in `Testing/Temporary/LastTest.log` for
  each build. The Windows [workflow](https://github.com/casanovaalonso/caldera/blob/8bfb544a6e839de7e000ea7e7fa8b2d4e48ed3a9/.github/workflows/ci.yml)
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
