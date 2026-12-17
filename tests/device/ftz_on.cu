// Device half, compiled with -ftz=true: the variant under measurement.
#define FTZ_RUN run_ftz_on
#define FTZ_RUN_ATAN2 run_ftz_on_atan2
#define FTZ_RUN_HYPOT run_ftz_on_hypot
#define FTZ_RUN_POW run_ftz_on_pow
#define FTZ_RUN_FMOD run_ftz_on_fmod
#define FTZ_RUN_REMAINDER run_ftz_on_remainder
#define FTZ_RUN_FMA run_ftz_on_fma
#include "ftz_kernel.h"
