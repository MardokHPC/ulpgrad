image nvidia/cuda:12.8.1-devel-ubuntu24.04 (nvcc 12.8), host half built with -O3 -march=native -ffp-contract=off, ulpgrad 327105d4f064, run of 2026-12-30.

| arch | GPU | driver | suites | parity comparisons | bound comparisons | alpaka | container s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sm_75 | Tesla T4 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 368 s build + 1.8 s run | 601.3 |
| sm_80 | NVIDIA A100-SXM4-40GB | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 309 s build + 2.0 s run | 485.5 |
| sm_86 | NVIDIA A10 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 279 s build + 0.8 s run | 433.4 |
| sm_89 | NVIDIA L4 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 429 s build + 1.1 s run | 674.9 |
| sm_90 | NVIDIA H200 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 344 s build + 1.4 s run | 617.7 |
| sm_100 | NVIDIA B200 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 84 s build + 4.0 s run | 158.4 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 4/4 PASS, 63 s build + 2.8 s run | 107.2 |
