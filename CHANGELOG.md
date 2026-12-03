# Changelog

## [0.3.0] - 2026-12-03

- `gelu_tanh`, the tanh approximation of GELU, at 4 ULP. The argument is carried as a `hi + lo` pair:
  in the negative tail an absolute error of the argument is a relative error of the result, and one
  float32 argument measures 228 ULP over `[-16, -0.5)`. The folded tail measures 2 ULP and the
  exponential sets the 4. Golden reference, host suite, freshness test and the device slot come with
  it; the other ten functions keep their measured bounds.

## [0.2.0] - 2026-12-03

- `expm1` at 1 ULP: `(2^k - 1) + 2^k·r·Q(r)` over the reduction `exp` already performs, so no extra
  fit and no cancellation near zero. Golden reference, host suite, freshness test and the device
  slot come with it; the other nine functions keep their measured bounds.

## [0.1.0] - 2026-11-16

- `exp`, `exp2`, `rsqrt`, `log`, `log2`, `log1p` at 1 ULP; `tanh`, `sigmoid`, `silu` at 2 ULP.
  Header-only, no CUDA header in the public API. Bounds live in `ulpgrad/tables.h`, generated from
  `data/error-bounds.json` and checked by CI.
- Golden `float32` reference (mpmath, 40 digits) under `data/reference/`, with host test suites and a
  device parity check over all golden points.
- CI: host suites on Ubuntu and Windows, device compile on Ubuntu.
