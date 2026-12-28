// Host only. Do not copy this file into an Arduino sketch.
#include "vww_core.h"
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

namespace {
unsigned calls;
void progress() { ++calls; }
alignas(float) uint8_t arena[VWW_WORKSPACE_BYTES + 32];
uint8_t rgb[128*128*3];
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    memset(arena, 0xA5, sizeof(arena));
    for (;;) {
        const size_t n = fread(rgb, 1, sizeof(rgb), stdin);
        if (!n && feof(stdin)) return 0;
        if (n != sizeof(rgb)) return 2;
        float result[2];
        for (int i=0; i<2; ++i) {
            calls = 0;
            result[i] = vww_predict(rgb, i != 0, arena+16, progress);
            if (calls != 34) return 3;
            for (int k=0; k<16; ++k)
                if (arena[k]!=0xA5 || arena[VWW_WORKSPACE_BYTES+16+k]!=0xA5) return 4;
        }
        if (fwrite(result, sizeof(float), 2, stdout) != 2) return 5;
    }
}
