# sna2digitaltape

A ZX Spectrum tape from a snapshot, `.sna` or `.z80`, of a 48K, 128K, +2, +2A, +3 or Pentagon 128. The
tape is meant to be played from a digital source: a WAV from a phone, a computer or a CD player into the
EAR socket. It starts with an ordinary BASIC program that `LOAD ""` takes. That program brings in a fast
loader, which loads the snapshot in A1 blocks and starts the game where the snapshot left it. Of the
loader, 20-24 bytes are left behind, below the game's stack pointer.

```sh
make                                          # needs a C compiler and zlib
./sna2digitaltape game.z80 -o game.wav        # or .tzx, .pzx
./sna2digitaltape game.sna -o game.wav --rate-cd --rom standard
```

It is one program, with nothing to install and no tools to call: copy it anywhere.

**Status:** everything here has run only in simulation, on a cycle-counting Z80 core with each model's
contention and the tape's edges (the test, below; the A1 format was also put through a model of a player
and the EAR input, in [zx-p4-tape](https://github.com/JSmith01/zx-p4-tape/tree/experiment/sna2tape/dig)). It has not been tried on a
real Spectrum yet.

## How fast

A1 carries 2 bits a half-period, about 3.5 KB/s, against the ROM's 170 bytes/s; and the snapshot is
packed with ZX0. On 100 classic 48K games from 1986-1988, the game starts 11.3-19.0 s after the tape
does, 16.4 s in the median; about 7.4 s of that is the BASIC part, which loads at the ROM's own speed. On
54 128K snapshots the game starts after 10.4-34.8 s, 17.9 s in the median.

## Options

| option | |
|---|---|
| `-o`, `--out FILE` | the tape: `.wav` (16-bit mono), `.tzx` or `.pzx` |
| `--rom fast` | the BASIC part with bits and pilots cut close to what the ROM's loader takes (with a 10% margin) and no pause after its header. The default. |
| `--rom standard` | the BASIC part as the ROM saves it, 1 s pauses |
| `--rate HZ` | for a WAV: the sample rate, 48000 by default |
| `--rate-cd` | for a WAV: 44100, as on a CD |
| `--name NAME` | the program's name on the tape (default: the file's name) |
| `--quick` | ZX0's quick mode: a slightly longer tape, made in a few seconds instead of up to half a minute |
| `--target auto` | a 128K snapshot makes a 128K tape, unless its paging is locked as a 48K has it: then a 48K tape, which loads on a 48K too. The default. |
| `--target 48k` | the 48K the Z80 sees of any snapshot, as a 48K tape |

It reports where everything went:

```
snapshot: 128K, PC c100, SP ff00, IM 1, interrupts on, $7FFD 14, AY
loader X: a800-acd6 (1239 bytes; its own bytes pack to 7)
  code 1098 bytes, 699 packed in the REM line (820 with the stub)
W: bf47-bf55 (15 bytes, packed to 5, X's bytes with them)
R: bf56-bff1 (156 bytes), in a run of 4905 bytes of 0; filled with 0
T: feeb-feff (21 bytes, below SP): left behind
blocks: 16384 bytes at c000, 23487 bytes at 4000, 23897 bytes at 4ab7
  the 48K the Z80 sees: both packed, one block
  (estimates: as is 12.5 s, both packed, one block 8.0 s, low packed, high as is 10.4 s, ...)
  banks first: 0: 11562 packed, 1: 7 packed, 3: as is, 6: 958 packed, 7: 10960 packed
tape: 28.5 s (ROM stage 7.9 s)
```

## How it loads

A snapshot's RAM is all the game's, so the loader borrows some of it and gives it back.

1. **The BASIC part.** The ROM loads a BASIC program whose line 1 is a REM holding the loader, packed with
   ZX0; line 2 calls it. On a 128K, +2A or +3 it pages in the 48K ROM and bank 0 (a 48K tape locks the
   paging there; a 128K tape first checks that it is on a 128K, and stops with `4 Out of memory` if not).
   It unpacks the loader to **X**: about 1 KB of the snapshot's RAM that no model contends, chosen where
   the snapshot's own bytes there pack best. For a 48K tape that is anywhere in `$8000-$FFFF`, for a 128K
   tape in bank 2.
2. **A 128K's other banks** come first: all but 5, 2 and the one at `$C000`. Each is paged in at `$C000`
   in turn. Those that pack come as many to an A1 block as fit below X, and are unpacked from there; the
   rest load straight to `$C000`.
3. **The 48K the Z80 sees** loads around X: the part below X and the part above it, each packed or as it
   is, in one block or two, whichever loads and unpacks soonest. Interrupts stay off from here on. A 128K
   tape then sets `$1FFD`'s ROM bit, the snapshot's `$7FFD` (its lock too), and the AY's registers.
4. **The finishing code** is in that RAM too, in **R**: a run of one value as long as the code, about
   160 bytes, anywhere. Just before R is **W**, whose bytes pack well enough to make room for X's own
   bytes, packed, as well. The code puts X's bytes back over the loader, unpacks W in place, and sets I,
   IM, the border, IX, IY and the alternate registers.
5. **T**, the last 20-24 bytes, sits just below the snapshot's SP. It fills R back with its value, takes
   DE, BC, HL and AF from its own tail, and jumps to the PC, with EI if the snapshot had interrupts on. R
   is set so that the R register is the snapshot's when the game's first instruction runs.

What is left is T's bytes, in the part of the stack the game's next pushes overwrite. If no run of one
value is long enough for R, R goes into the screen, where its fill changes the fewest visible pixels:
pixels whose ink and paper are the same don't count, and the top and bottom rows count least. The report
says how many change. If SP has no RAM below it, T goes into the screen too.

**A Pentagon 128** needs nothing of its own: it pages as a 128K does and has no contended memory, which
the loader doesn't count on. Its snapshots make ordinary 128K tapes, which load on a 128K, +2, +2A and +3
too; there a game that counts on the Pentagon's timing may run differently, and the report says so. A
`.sna` taken with the TR-DOS ROM paged in is refused, as a tape can't page it back. The Scorpion's paging
is not supported.

## The A1 format

Lengths in T-states at 3.5 MHz. A pilot of 1024 halves of 720-756 T, a sync of 360 and 480 T, two check
bytes, the data, and a terminator half. Each byte is four halves, the most significant pair first; a pair
`k` is a half of `144 + 72k` T. The check is two 8-bit sums (Fletcher-style) that come to zero. There is
no other redundancy: a digital player has no dropouts, and a bad block stops the loader with a red border.

The WAV places each edge at its exact time between samples, as a band-limited step, and moves it so that
the wave crosses zero where the format says. The TZX and PZX are for emulators; A1's short halves need
one that plays tape pulses exactly and in real time. The design and the measurements behind it are in
zx-p4-tape's [`dig/`](https://github.com/JSmith01/zx-p4-tape/tree/experiment/sna2tape/dig) and [`docs/experiments/`](https://github.com/JSmith01/zx-p4-tape/tree/experiment/sna2tape/docs/experiments).

## Testing

```sh
make test                                     # a minute or two
```

`test/test_tapes.py` makes up eleven snapshots, each sending the planner a different way (R in a run or
in the screen, packed or plain blocks, SP at the top of RAM, 128K banks packed and plain, a locked 128K, a
Pentagon's, `.sna` and `.z80`). It makes their tapes and runs them on the Z80 core (`test/z80.py`), as a
48K, 128K, +3 and Pentagon, with no ROM needed: the BASIC part is checked as bytes, the program put where
`LOAD` would put it, and its code called as `RANDOMIZE USR` calls it. From there the core plays the A1
part from the TZX, or from a WAV at 44.1 or 48 kHz through a comparator. Where the loader jumps to the
game, every register must be the snapshot's, and all of RAM but what the report says is left behind; on a
128K, all eight banks, the paging and the AY too. A 2 ms dropout must stop the loader with a red border,
and a 128K tape on a 48K must stop with `4 Out of memory`.

## The code it carries

`sna2digitaltape.c` writes the Z80 code itself, but for two pieces assembled in advance into `blobs.h`:
the A1 loader (`asm/digload.asm`) and the ZX0 unpacker (`asm/dzx0_standard.asm`), with the words that
hold an address marked so they can be moved. After changing either, or the BASIC line, remake it with
`make blobs` (needs [sjasmplus](https://github.com/z00m128/sjasmplus)).

This is the C port of [`dig/sna2tape.py`](https://github.com/JSmith01/zx-p4-tape/tree/experiment/sna2tape/dig/sna2tape.py) in zx-p4-tape, and writes the same
tapes, byte for byte; that repository's test runs both and compares them.

## Licence

MIT: see [LICENSE](LICENSE). The ZX0 compressor in `sna2digitaltape.c` and `asm/dzx0_standard.asm` are
Einar Saukas's [ZX0](https://github.com/einar-saukas/ZX0) (the unpacker with Urusergi), under the BSD
3-clause licence in [LICENSE.zx0](LICENSE.zx0).
