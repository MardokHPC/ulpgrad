Modal, image nvidia/cuda:12.8.1-devel-ubuntu24.04 (nvcc 12.8), host half built with -O3 -march=native -ffp-contract=off, ulpgrad 21c60d9, run of 2026-12-11.

Every row was measured with the ptx sign xor in `include/ulpgrad/detail/bits.h` (`detail::negate`, commit 21c60d9). Before it the same check read 3/4 on sm_100 and sm_120: `ftz_check` failed on 4,423 golden and 8,388,607 sweep points, 249 points outside the bound, `atan2` 159 of them.

| arch | GPU | driver | suites | parity comparisons | bound comparisons | container s |
| --- | --- | --- | --- | --- | --- | --- |
| sm_75 | Tesla T4 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 32.7 |
| sm_80 | NVIDIA A100-SXM4-40GB | 620.70.10 | 4/4 PASS | 3,131,753 | 202,969 | 49.0 |
| sm_86 | NVIDIA A10 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 20.2 |
| sm_89 | NVIDIA L4 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 32.0 |
| sm_90 | NVIDIA H100 80GB HBM3 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 18.9 |
| sm_100 | NVIDIA B200 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 12.1 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 18.1 |

Reassembled, not regenerated: `tools/modal_device_check.py` writes this file inside the container, so the seven rows were collected from four passes of the same evening, split `--only sm_100`, `--only sm_120`, `--only sm_75,sm_80,sm_86,sm_89` and `--only sm_90`. A figure the console did not print is `null` in the JSON beside this file, never a guess; the A100's driver 620.70.10 is the host driver that pass received.

Every row: `exp_smoke` 20 of 20, `harness_selfcheck` 1 of 1, `fp64_smoke` 2 of 2, and `ftz_check` PASS with `Totals: 0 golden + 0 sweep mismatching points, 0 host mismatches, 0 points outside the bound, atan2 ok, hypot ok`.
