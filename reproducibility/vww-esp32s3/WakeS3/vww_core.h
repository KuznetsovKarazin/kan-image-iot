#ifndef VWW_CORE_H
#define VWW_CORE_H
#include <stddef.h>
#include <stdint.h>

// RGB888 row-major 128x128x3. Supply a separate, 4-byte aligned workspace.
// Weights are embedded as const arrays in flash. No allocations occur in inference.
constexpr size_t VWW_WORKSPACE_BYTES = 160u * 1024u;
typedef void (*VwwProgress)();
float vww_predict(const uint8_t* rgb, bool reflect, void* workspace,
                  VwwProgress progress = nullptr);
#endif
