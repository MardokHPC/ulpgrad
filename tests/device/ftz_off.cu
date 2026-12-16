// Device half, compiled with -ftz=false: the reference variant.
#define FTZ_RUN run_ftz_off
#define FTZ_RUN_ATAN2 run_ftz_off_atan2
#define FTZ_RUN_HYPOT run_ftz_off_hypot
#define FTZ_RUN_POW run_ftz_off_pow
#include "ftz_kernel.h"
