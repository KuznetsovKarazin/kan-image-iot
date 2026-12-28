/* H3-MLP seed 42. A host loads raw inputs once and requests one policy at a time.
   Preparation generates the weights and build ID locally. No photos in firmware. */
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <esp_arduino_version.h>
#include <math.h>
#include "vww_build.h"
#include "vww_core.h"

#if !defined(CONFIG_IDF_TARGET_ESP32S3)
#error "Select an ESP32-S3 board"
#endif

static const double kT = 0.45884487499287313;
static const double kW = 0.12818091694697703;
static const unsigned kBytes = 128 * 128 * 3;
static const unsigned kBlock = 1024;
static uint8_t* rgb = nullptr;
static void* workspace = nullptr;
static const char* workspaceRam = "none";
static const char* frameRam = "none";
static bool loaded = false;
static uint32_t imageCRC = 0;
static int64_t lastYield = 0;
static unsigned wakeTicks = 0;

static void* allocateBuffer(size_t bytes, const char** where) {
  void* p = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (p) {
    *where = "internal";
  } else {
    p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p) *where = "psram";
  }
  return p;
}

static void progressWake() {
  if (esp_timer_get_time() - lastYield >= 500000) {
    vTaskDelay(1);
    lastYield = esp_timer_get_time();
    ++wakeTicks;
  }
}

static uint32_t checkFrame() {
  uint32_t value = ~0u;
  for (unsigned i = 0; i < kBytes; ++i) {
    value ^= rgb[i];
    for (unsigned j = 0; j < 8; ++j)
      value = (value >> 1) ^ ((value & 1u) ? 0xedb88320u : 0u);
  }
  return ~value;
}

static void receiveWake(uint32_t expected) {
  loaded = false;
  Serial.printf("READY %u %u\n", kBytes, kBlock);
  for (unsigned pos = 0; pos < kBytes; pos += kBlock) {
    if (Serial.readBytes((char*)rgb + pos, kBlock) != kBlock) {
      Serial.println("ERR incomplete_frame");
      return;
    }
    Serial.printf("ACK %u\n", pos + kBlock);
  }
  imageCRC = checkFrame();
  loaded = imageCRC == expected;
  if (!loaded) Serial.println("ERR bad_crc");
  else Serial.printf("FRAME %08lx\n", (unsigned long)imageCRC);
}

static void measureWake(char mode, unsigned n, uint32_t expected) {
  if (!loaded || expected != imageCRC || n < 1 || n > 1000 ||
      (mode != 'S' && mode != 'M' && mode != 'F')) {
    Serial.println("ERR invalid_run");
    return;
  }
  // No serial activity, allocation or input transfer between these timestamps.
  // Time includes transformation, normalization, gating and the cooperative idle tick.
  unsigned extra = 0, positives = 0;
  bool stable = true;
  float p0 = -1, q0 = -1;
  wakeTicks = 0;
  vTaskDelay(1);
  lastYield = esp_timer_get_time();
  const int64_t start = esp_timer_get_time();
  for (unsigned i = 0; i < n; ++i) {
    const float p = vww_predict(rgb, false, workspace, progressWake);
    const bool again = mode == 'F' || (mode == 'M' && fabs((double)p - kT) <= kW);
    float q = -1;
    if (again) {
      q = vww_predict(rgb, true, workspace, progressWake);
      ++extra;
    }
    if (i == 0) { p0 = p; q0 = q; }
    else if (p0 != p || q0 != q) stable = false;
    positives += (again ? ((double)p + q) * 0.5 : (double)p) >= kT;
  }
  const int64_t elapsed = esp_timer_get_time() - start;
  Serial.printf("RESULT %08lx %c %u %lld %u %u %.9g %.9g %u %u %u\n",
    (unsigned long)imageCRC, mode, n, (long long)elapsed, extra, positives,
    (double)p0, (double)q0, (unsigned)stable, wakeTicks, getCpuFrequencyMhz());
}

static void reportWake() {
  if (!workspace || !rgb) {
    Serial.printf("ERR memory workspace=%s frame=%s largest_internal=%u\n",
                  workspaceRam, frameRam, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT));
    return;
  }
  Serial.printf("WAKE3 %s %s %u %u.%u.%u %s %s %u %u %u %u %u %u %u\n",
    VWW_BUILD_ID, ESP.getChipModel(), getCpuFrequencyMhz(),
    ESP_ARDUINO_VERSION_MAJOR, ESP_ARDUINO_VERSION_MINOR, ESP_ARDUINO_VERSION_PATCH,
    workspaceRam, frameRam, (unsigned)VWW_WORKSPACE_BYTES, kBytes,
    (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getPsramSize(), (unsigned)ESP.getFlashChipSize(),
    (unsigned)ESP.getChipRevision(), (unsigned)configTICK_RATE_HZ);
}

void setup() {
  // Reserve the largest contiguous buffer first.
  workspace = allocateBuffer(VWW_WORKSPACE_BYTES, &workspaceRam);
  rgb = (uint8_t*)allocateBuffer(kBytes, &frameRam);
  Serial.setRxBufferSize(4096);
  Serial.begin(921600);
  Serial.setTimeout(8000);
}

void loop() {
  if (Serial.available() <= 0) { delay(1); return; }
  char line[80];
  size_t len = Serial.readBytesUntil('\n', line, sizeof(line)-1);
  line[len] = '\0';
  if (!len) return;
  unsigned long crc = 0;
  unsigned n = 0;
  char mode = 0;
  if (strcmp(line, "HELLO") == 0 || !workspace || !rgb) reportWake();
  else if (sscanf(line, "LOAD %lx", &crc)==1) receiveWake((uint32_t)crc);
  else if (sscanf(line, "RUN %c %u %lx", &mode, &n, &crc)==3)
    measureWake(mode, n, (uint32_t)crc);
  else Serial.println("ERR unknown_command");
}
