# Integer filter + CNN baseline (SPEC.md, Task 10.1).
# Host:  make -C cpu_baseline test
# Board: make -C cpu_baseline test CC=gcc CFLAGS="-std=c99 -O3 -Wall -Wextra -Werror -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard"

CC ?= gcc
CFLAGS ?= -std=c99 -O3 -Wall -Wextra -Werror
VECTORS ?= ../vectors/sample

.PHONY: test clean

test: cnn_int
	./cnn_int $(VECTORS)

cnn_int: cnn_int.c
	$(CC) $(CFLAGS) -o $@ cnn_int.c

clean:
	rm -f cnn_int
