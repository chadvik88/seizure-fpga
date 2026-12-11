# CPU baseline

`cnn_int.c` is a C99 port of the integer filter and CNN. It reads a profile blob and a vector set, and it exits 0 only when the filtered signal, the CNN input, the layer tensors and the score match the expected files.

This is the part of Task 10.1 that can run without the board. It does not close the Phase 10 gate. The board build (`-mcpu=cortex-a9 -mfpu=neon`), the NumPy timing, the Siena check and `reports/final_report.md` still wait on the Vivado and PYNQ gates.

```bash
make -C cpu_baseline test
make -C cpu_baseline test VECTORS=../vectors/sample
```

The program also takes several set directories: `./cnn_int ../vectors/sample ../vectors/another`.
