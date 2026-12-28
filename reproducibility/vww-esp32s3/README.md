# Selective reflection on an ESP32-S3

This is a hardware follow-up to the [Wake Vision evaluation](../vww-reflection/transfer) at revision `6d5ab94f`. We tested the H3–MLP seed 42 detector on one ESP32-S3 at 240 MHz. The central result is a reduction in mean inference time with little change in the upper tail relative to always evaluating both views.

| Original delivered first | Second views / 384 | Mean (s) | Median (s) | p95 (s) | USB input estimate (J/request) | Correct / 128 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single view | 0 | 8.045 | 8.045 | 8.066 | 2.743 | 107 | 7 | 14 |
| Threshold band | 42 | 8.926 | 8.046 | 16.099 | 3.042 | 108 | 6 | 14 |
| Full average | 384 | 16.091 | 16.090 | 16.132 | 5.487 | 108 | 6 | 14 |

Selective inference took 44.53% less time on average than full averaging and 10.95% more than one pass. The paired mean time saved relative to full averaging was 7.166 s (95% interval 6.725–7.544 s). The estimated energy saving relative to full averaging was 44.55%. Selective inference used 10.90% more energy than a single pass. The power draw while computing was practically constant across modes, about 340 mW. The absolute times refer to a scalar FP32 implementation with no camera or image transfer in the timed interval.

## Reproduce the numbers offline

From this directory run `python -B verify.py` with Python 3.12 and its standard library. The verifier checks the file manifest, the fixed selection grid, all recorded replies, the balanced schedule, gates, labels and scores against the CPU predictions in [cases.csv](acquire/cases.csv). It recalculates the table, paired timing intervals, power window quality and the effect of shifting window boundaries. In the repository it also compares the 132 records to the sibling CPU table. For a separate copy use `python -B verify.py --primary PATH/primary_images.csv`.

- [requests.csv](measurements/requests.csv) preserves device replies including the input CRC, policy, count, elapsed microseconds, extra passes, positives, scores, repeat stability flag, yield ticks and MHz. The four diagnostic images and all warmups are excluded from the timing estimates.
- [windows.csv](measurements/windows.csv) preserves energy window boundaries, group sizes, order and the device replies from warmups and batches. All host times in this export use the first meter report as time zero.
- [meter.bin.xz](measurements/meter.bin.xz) retains every measured voltage/current pair and the observed host arrival time of each packet. Decompress with the standard lzma module. Each little-endian record has layout `<Q8I` with time in ns, followed by four interleaved pairs in units of 0.00001 V and 0.00001 A. Use packet arrivals for the window boundaries. Nominal offsets inside a packet can overlap those of a neighboring packet because of USB jitter.
- [pack.py](pack.py) converts a private session ZIP into the three files above. The acquisition decoder checks each HID checksum before export. Raw protocol headers, reconstructed intra-packet timestamps and host identifiers are omitted. The public verifier checks the exported data rather than the original USB packets.

## What was measured

The study session on 28 December 2026 used 4 MiB flash, 2 MiB PSRAM, Arduino-ESP32 3.3.13 and build `444497a18434566576c4`. Both the 160 KiB workspace and the 48 KiB RGB input were allocated in internal memory. This gives the size of those two buffers, not peak memory. A prior full-flash check had produced inconsistent aggregate checksums in an unrelated region outside the application. The installed application was verified separately. We cannot infer whole-device integrity or between-board variability from this run.

The [firmware](WakeS3/WakeS3.ino) uses the [scalar core](WakeS3/vww_core.cpp) for the original image and, when requested, its horizontal reflection. The threshold t = 0.45884487499287313 and half-width w = 0.12818091694697703 were fixed on COCO. Single uses p. Full uses (p+q)/2. The threshold band averages only when |p−t| ≤ w. The positive decision includes equality. Board timing includes normalization, reflection when needed, the network, the decision and cooperative scheduling. The 49,152-byte RGB transfer and serial response are outside timing.

We selected 32 systematic midpoints in each of test shards 0, 8, 16 and 24. For shard size N and j from 0 to 31, the zero-based row is floor((2j+1)N/64). The 128 images include 58 positives. Each method occupied each of the three positions once per image during three repetitions. We averaged repetitions before computing quantiles and resampled whole paired image records within shard 10,000 times (seed 20261227, percentile limits). These are descriptive intervals conditional on the fitted model, chosen images and one board.

There were no board-to-CPU gate or class differences. The maximum absolute score deviation was 1.16e-6. Fourteen of 128 originals triggered repetition. Compared with single, the selective rule fixed a miss and a false alarm and introduced a miss. Selective and full predictions agreed on these 128 originals, while they differed on 27 of the 6971 originals in the larger CPU study. Reversing the input order offline using recorded full scores gives 10 inconsistent pairs under single and 2 under selective. This reversal was calculated from the scores and was not a second timed run. No claim of equivalent accuracy follows.

## Exploratory energy estimate

We formed eight groups by shard and whether the selective rule evaluated the second view. The first image in each group represented that group. The weights were 28, 4, 30, 2, 26, 6, 30 and 2. Each case and mode had three windows, each with a separate warmup followed by three requests. A FNIRSI FNB58 captured USB input measurements during this separate series. No idle subtraction was applied. The measurement boundary includes the board and downstream cable losses.

For each window, discard reports received within 300 ms of either boundary. Average the products of voltage and current, then multiply by the device busy time for the entire batch and divide by three. Take the median of three estimates for each case and mode. Average those eight medians weighted by the group counts above. An unweighted average would give two-pass cases half of the total mass instead of 14/128.

All 72 windows met the [acquisition criteria](acquire/power_series.py). The analysis retained 64,181 of 87,306 reports. Arrival rates were 24.998–25.008 reports/s in the trimmed windows, with four readings per report. The largest gap was 104.7 ms. Replacing the 300 ms trim with 0, 500, 1000 or 2000 ms changed the saving by less than 0.003 percentage points. This post hoc check concerns timing boundaries. It does not establish absolute meter calibration. The estimate uses eight images on one board. Energy was not measured for all 128 images or on other hardware.

## Optional model replay and new acquisition

Vitalii Kosolapov provided the VWW-KOS-01 detector and original training run. Obtain the [source checkpoint](https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights) separately under the applicable terms. The [exporter](export.py) verifies the exact checkpoint digest. The generated header, weights, images, board backups and compiled application are excluded. Obtain Wake Vision and prepare the arrays following [the transfer protocol](../vww-reflection/transfer/README.md). For each row in acquire/cases.csv, export the bytes at source_index in images.npy in C order as acquire/work/frames/ID.rgb using the id column for ID. The verifier for pixel replay checks SHA-256 and device CRC values.

```sh
python export.py --checkpoint PATH/kan_person_detector_best.pt --out WakeS3/vww_weights.h
python replay_pixels.py --frames acquire/work/frames --header WakeS3/vww_weights.h
```

With g++ 14.2.0, the desktop replay of the same C++ core on all 264 views agreed on decisions with both the board and the saved CPU reference. The largest absolute deviation from the board scores was below 6e-7. The core is an inference reference. It has not been optimized for streaming video.

The [acquisition code](acquire) is separate from the offline verifier. For a compatible board with the sketch already installed, use Python 3.12 with pyserial 3.5 and hidapi 0.16.0. Select the correct serial port explicitly. The study and energy acquisition functions are run.acquire and power_series.capture. The instrument connection is independent of the serial port. A fresh run must use a new directory. No flash installer is included. The recorded build used the following compile configuration.

```sh
arduino-cli compile --fqbn esp32:esp32:esp32s3:USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,PSRAM=enabled,FlashSize=4M,FlashMode=qio,PartitionScheme=default,CPUFreq=240 WakeS3
```

The acquisition decoder follows published, independently implemented descriptions of the [FNB58 protocol](https://github.com/baryluk/fnirsi-usb-power-data-logger/blob/746e4d38515a5309156cc96fb466cd6e29c771c0/fnirsi_logger.py) and [OpenFNB58](https://github.com/yeckel/OpenFNB58/tree/0a817fd07c6c1448a73412156f891006c32fbc6c). AI assistance was used to develop the implementation, verify the analysis and prepare the text. The measurement data come from the physical session.
