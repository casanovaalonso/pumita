# Independent validation prompt for Qwen4 H64 expert placement

You are the independent performance reviewer. Run the experiment, inspect
the logs and write a reproducible report. Determine whether frequency-based
placement improves single-user generation on an RX 9070 XT while preserving
every greedy output ID. A regression or inconclusive result is useful.
Do not optimize the profiles, choose inputs based on timings, or change
the decision rule once the measurements start.

## Freeze the inputs and environment

1. Use clean, short-path checkouts of
   [Quantizame Esta](https://github.com/casanovaalonso/quantizame-esta/tree/b0b97fecb20b04781df0a17808dec9dcca0fcfee)
   and [Caldera](https://github.com/casanovaalonso/caldera/tree/42bbfe26265de9c16a4d6d0e4f149e8564c7c406).
   Read their instructions. Use the same Caldera binary for both arms.
   Follow the [Windows build instructions](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera#windows-quick-start)
   on the model card, using the Caldera revision above in place of its older checkout.
   Use HIP 6.4, gfx1201 and the fused H64 reader (AUTO on gfx1201).
   Reuse local weights and the level table after verifying the hashes below.
   Record the actual binary and runtime DLL hashes, device ID, driver, OS,
   power limit, clocks, temperature and memory headroom where available.
2. Use **uniform H64** and the two files in Caldera's `data/profiles` directory.
   Verify each profile contains all 40 × 256 distinct pairs, and that
   the inverse index matches the pair order. Check that B is byte-identical
   to `results/qwen4-caldera/h64-frequency.prof` in the quantizer.
   Do not substitute STQ, the mixed pack, or the coactivation profile.

| Artifact | SHA-256 |
|---|---|
| Qwen4-35B-A3B-Trellis-H64.basalt | `26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3` |
| levels.f32le | `ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f` |
| A · qwen4exp-40x256.prof | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| B · qwen4-h64-frequency.prof | `cf3d8f1ef47fa05a28e37450821ef5f10a17850f20a7f3472c9611fdd16aba9a` |

3. Before measuring, prepare **32 fresh prompts** from independent sources
   or newly written material, eight each for English, Spanish, code and math.
   Use distinct documents, avoid templates and keep a separate warm-up.
   Do not use any existing fit, development, benchmark or historical evaluation
   windows. Record provenance, tokenizer revision and special-token policy.
   Verify the tokenizer against the pack, then freeze exactly 128 input IDs
   per prompt, including the warm-up. Check for duplicate prefixes and
   overlap with available fit and development IDs. Disclose any checks that
   cannot be performed. Save the input manifest, its hash, schedule and
   decision rule before the first timed run. Do not select prompts on output.
4. Work in a new results directory. Leave historical runs, checkpoints,
   reader binaries, default profiles and model files untouched. Do not resume
   the historical evaluation, launch the teacher, publish, or push.
   Use the GPU exclusively. If another workload is active, wait.

## Run a paired crossover

Write your own small driver and independent rate calculation from Caldera's
serve protocol. Do not import the previous timing, scoring or ABBA scripts.
Use the same arguments for every process except the explicit profile path.

```text
basalt.exe --serve --model MODEL --gpu 0 --expert-profile PROFILE --max-context 1024 --prompt-cache 0 --spec 0 --ple-io direct --eos-ids 248319
```

Expose only the intended Radeon using HIP_VISIBLE_DEVICES. The process sees
that card as GPU 0. Check the actual device in stderr. Keep profiling off
for throughput. Use a new process per leg and a separate stderr log.
Wait for READY, issue one unmeasured `GEN 64 temperature=0` request, then
four `GEN 512 temperature=0` requests, each followed on the same line by
a space and the comma-separated token IDs. Read each T record and DONE
before the next request. Send QUIT and check the exit code. The stop ID
matches the pilot's fixed-length setup. Record any early stop.

- Shuffle within each domain using Python random.Random(9070) in the order
  English, Spanish, code, math. Make eight blocks, one prompt per domain
  in each block. Rotate the domain order by the zero-based block index
  modulo four. Keep prompt order identical across all legs of a block.
- Run two sessions. In session one, alternate ABBA and BAAB by block,
  starting with ABBA. In session two, reverse block order and swap the
  schedule for each block. Allow the device to return to its initial idle
  state before session two. Record background load and thermal conditions.
  The full design has 64 processes and 131,072 measured output IDs.
- Confirm the exact selected profile, 10,240 pre-filled slots and 10,240
  resident experts. A rounded 100% is insufficient. Verify 128 input IDs,
  zero reuse, no speculation, 512 returned IDs and a length finish.
  Check the warm-up separately. Compare the entire output sequence for each
  prompt across both arms and both sessions. Report the first mismatch,
  its position and both IDs. Token equality does not prove equal logits.
- Save raw timings, output IDs, process logs, exit codes and errors. Keep
  all slow runs. On an external interruption preserve the partial block
  and rerun that entire block once. Do not retry a genuine mismatch or
  discard it. If the design remains incomplete, report that limitation.

## Decide and report

Use the engine's DONE decode milliseconds. Verify field meanings in source.
Pool by dividing total generated tokens by total decode seconds per arm.
Report prefill and startup separately, plus wall time as a cross-check.
The primary gain is `100 × (rate_B / rate_A − 1)`. Report each session,
domain and prompt, including the largest regression and all anomalous runs.

For a paired 95% interval, resample eight block IDs with replacement
10,000 times using seed 9071. Keep all legs and both sessions together
for each drawn block. Recompute the pooled gain for each draw and take
the 2.5th and 97.5th percentiles. State that this interval reflects only
eight blocks on one device. Individual tokens are not independent samples.

Call the improvement supported only with complete valid data, identical
output IDs, positive gain in both sessions and a lower interval bound
above zero. If any IDs differ, report a parity failure irrespective of
speed. A wholly negative interval indicates a regression. Otherwise
report an inconclusive result. Do not require the pilot's gain to repeat.

Return a two-paragraph verdict in Spanish and an English Markdown report
with raw evidence paths, commands, hashes, environment, exclusions and the
independent driver. Compare with the published pilot only after locking
the independent results. Recommend whether to keep the profile optional.
Do not change runtime defaults.
