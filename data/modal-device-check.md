Modal, image nvidia/cuda:12.8.1-devel-ubuntu24.04 (nvcc 12.8), host half built with -O3 -march=native -ffp-contract=off, ulpgrad 416213916ee0, run of 2026-12-11.

| arch | GPU | driver | suites | parity comparisons | bound comparisons | container s |
| --- | --- | --- | --- | --- | --- | --- |
| sm_75 | Tesla T4 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 30.1 |
| sm_80 | NVIDIA A100-SXM4-40GB | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 22.6 |
| sm_86 | NVIDIA A10 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 19.6 |
| sm_89 | NVIDIA L4 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 34.3 |
| sm_90 | NVIDIA H100 80GB HBM3 | 620.70.06 | 4/4 PASS | 3,131,753 | 202,969 | 19.7 |
| sm_100 | NVIDIA B200 | 620.70.06 | 3/4 PASS | 3,131,753 | 202,969 | 11.7 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.06 | 3/4 PASS | 3,131,753 | 202,969 | 12.1 |
