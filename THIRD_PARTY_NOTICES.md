# Pumita and third-party notices

Pumita's original code is available under the [MIT License](LICENSE).
Third-party code retains its own licenses and notices, including the sources
listed in [sources.lock.json](deps/sources.lock.json). Model weights, datasets
and external runtimes are distributed under their respective terms.

## llama.cpp and ggml

The core uses ggml-base for GGUF and quantization. The separate inference reader is based on [the project fork at 3b72f5d9390999bf31b2484505f71a2c08d704c5](https://github.com/casanovaalonso/llama.cpp/tree/3b72f5d9390999bf31b2484505f71a2c08d704c5). The [Trellis2 changes](results/trellis-amd/trellis2-decode.patch) add a 64-weight experimental format, CPU decoding and Vulkan kernels. The [adapter patch](deps/reader-vulkan-luid.patch) adds a Vulkan adapter identity query.

~~~text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## LookAtMyQuant

The direct state windows in the reader shader `trellis2_id.comp` draw on [LookAtMyQuant at 2de6663dd2d704337b6eecae820d210734825814](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2de6663dd2d704337b6eecae820d210734825814/runtime_cuda/mistral5). The attribution below is carried in the Trellis2 reader patch.

~~~text
MIT License

Copyright (c) 2026 Shin Megami Boson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~
