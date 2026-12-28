# Recover historical experiments

For the supported workflow, start with the [Windows kit](pumita-windows.md)
or the [quantization tutorial](pumita-quickstart.md). The root GGUF commands,
Vulkan reader, earlier models and llama.cpp experiments use different inputs,
builds and metrics. Keep those environments separate.

The local archive tag `archive/pumita-history-cleanup-20261228` points to
`0e77b86`, immediately before the historical file cleanup. With that history
available, inspect `docs/legacy-experiments.md` at that revision for the original
commands and links. The earlier baseline is `archive/pumita-pre-cleanup-20261228`
at `84c84dd`. Neither tag includes external model files.

To reproduce a historical run, use a separate checkout at the recorded
revision. Keep the corresponding compiler, dependency pins, reference weights
and evaluation inputs with that run. Historical scores do not validate a new kit.
The product tree retains regression fixtures, independent numerical references
and the dependencies of active tests.
