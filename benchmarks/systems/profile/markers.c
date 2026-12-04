#include <nvtx3/nvToolsExt.h>
void start(const char *name) { nvtxRangePushA(name); }
void finish(void) { nvtxRangePop(); }
