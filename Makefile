CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
PYTHON ?= python3

sna2digitaltape: sna2digitaltape.c blobs.h
	$(CC) $(CFLAGS) -o $@ sna2digitaltape.c -lz -lm -lpthread

# The tapes of eleven made-up snapshots, run on the Z80 core: a minute or two.
test: sna2digitaltape
	$(PYTHON) test/test_tapes.py

# blobs.h, after a change to asm/ or the BASIC line: needs sjasmplus.
blobs:
	$(PYTHON) tools/gen_blobs.py

clean:
	rm -f sna2digitaltape

.PHONY: test blobs clean
