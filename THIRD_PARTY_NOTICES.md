# Third-party notices

cuda-mock incorporates reverse-engineering results from the following project.

## ZLUDA

The appliance's mock CUDA driver (`appliance/stub/cuda_stub.cpp`) implements
NVIDIA's undocumented `cuGetExportTable` "dark API" so that statically-linked
cudart binaries run on the mock. The **export-table UUIDs and slot layouts**,
and the **integrity-check hash algorithm** (the `cumock_integrity` namespace,
ported byte-for-byte and verified against ZLUDA's own test vectors), are
derived from the ZLUDA project:

- Project: ZLUDA — https://github.com/vosen/ZLUDA
- Author: Andrzej Janik and contributors
- License: dual-licensed Apache-2.0 OR MIT; used here under the MIT terms.

MIT License text (as provided by ZLUDA):

```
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
```

## NVIDIA CUDA

cuda-mock is an independent, clean-room-style reimplementation of parts of the
CUDA runtime/driver **API surface** for testing on machines without an NVIDIA
GPU. It links against NVIDIA's headers where present (in the Docker appliance)
but ships no NVIDIA code. CUDA, cuBLAS, cuRAND, nvcc, and related marks are
trademarks of NVIDIA Corporation; this project is not affiliated with or
endorsed by NVIDIA.
