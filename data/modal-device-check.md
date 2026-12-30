image nvidia/cuda:12.8.1-devel-ubuntu24.04 (nvcc 12.8), host half built with -O3 -march=native -ffp-contract=off, ulpgrad 45a8108b3fcd, run of 2026-12-30.

| arch | GPU | driver | suites | parity comparisons | bound comparisons | container s |
| --- | --- | --- | --- | --- | --- | --- |
| sm_75 | Tesla T4 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 251.7 |
| sm_80 | NVIDIA A100-SXM4-40GB | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 217.9 |
| sm_86 | NVIDIA A10 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 159.5 |
| sm_89 | NVIDIA L4 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 170.5 |
| sm_90 | NVIDIA H100 80GB HBM3 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 205.6 |
| sm_100 | NVIDIA B200 | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 71.4 |
| sm_120 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.10 | 6/6 PASS | 43,886,841 | 1,408,668 | 46.2 |
