Modal, image nvidia/cuda:12.8.1-devel-ubuntu24.04 (nvcc 12.8), host half built with -O3 -march=native -ffp-contract=off, ulpgrad a76285a89f61, run of 2026-12-17.

Every row was measured at `a76285a` on the 0.7.0 tree: 34 float32 functions (347,384 golden
points) and the two fp64 functions (54,202 points), 7,899,040 parity comparisons and 356,912
bound comparisons per row, `ftz_check` ending in `Totals: 0 golden + 0 sweep mismatching
points, 0 host mismatches, 0 points outside the bound, atan2 ok, hypot ok, pow ok, fmod ok,
remainder ok, fma ok`. Two passes of `tools/modal_device_check.py` produced the seven rows:
`sm_100` and `sm_120` first, the other five after; the per-suite seconds and the compile map
are beside this file in `modal-device-check.json`.

| arch | GPU | driver | suites | parity comparisons | bound comparisons | container s |
| --- | --- | --- | --- | --- | --- | --- |
| sm_75 | Tesla T4 | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 67.6 |
| sm_80 | NVIDIA A100-SXM4-40GB | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 50.3 |
| sm_86 | NVIDIA A10 | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 34.8 |
| sm_89 | NVIDIA L4 | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 55.0 |
| sm_90 | NVIDIA H100 80GB HBM3 | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 42.7 |
| sm_100 | NVIDIA B200 | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 26.9 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.10 | 4/4 PASS | 7,899,040 | 356,912 | 21.7 |
