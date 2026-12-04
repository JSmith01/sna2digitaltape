#!/usr/bin/env python3
"""sna2digitaltape's tapes end to end on a Z80 core (test/z80.py), with no Spectrum ROM needed.

Each job makes up a snapshot, writes it as a .z80 (version 3) or a .sna, makes its tape with the
program, and reads the tape back. The ROM part is checked as bytes: a header, and a BASIC program
whose line 1 is the REM with the loader's code. Then, in place of the ROM loading it, the program goes
where LOAD would put it, and the REM line's code is called as RANDOMIZE USR calls it. From there the
core runs everything the tape does: the A1 part of the tape plays into the EAR port, from the TZX's
pulses or from the WAV's zero crossings. The job stops where the loader jumps to the snapshot's PC.
There every register must be the snapshot's, and all of RAM but the bytes the report says are left
behind (T, and R where its fill is in the screen). On a 128K that is all eight banks, and $7FFD,
$1FFD's ROM bit and the AY's registers must be the snapshot's too.

The core's memory is flat: paging only moves its contention. Banks here: an OUT to $7FFD, as the
machine decodes it, swaps $C000-$FFFF with the bank's own copy (bank 5 or 2 there is a copy of its own
address, enough for these tapes, which never write it through $C000).

The snapshots, each to send the planner a different way:

  roomy      zeros in the upper RAM, interrupts on (IM 1): R in a run, W inside it
  tight      no run of one value long enough for R outside the screen, IM 2, interrupts off: R in
             the attributes
  full       code everywhere and a busy screen: R goes into the screen and changes pixels
  noise      random bytes but 1 KB of zeros: nothing packs, so both blocks load as they are
  lownoise   random bytes up to $C000 but 2 KB of zeros at $8000, code above: only the high
             block is packed
  sna        roomy, as a .sna, SP at the top of RAM (T just below $10000)
  b128       128K, bank 4 at $C000, the AY in use: banks of code, zeros and noise (which loads as it
             is), several blocks of packed banks
  shadow     128K .sna: bank 7 at $C000 and on screen, the 128K ROM, locked, IM 2, interrupts off
  bank5      128K with bank 5 at $C000 and SP there: T goes at bank 5's own address
  pent       a Pentagon 128's (hardware 9): bank 3 at $C000, the AY
  lock48     128K locked as a 48K: a 48K tape, which loads on a 48K too

The 48K tapes run on a 48K, a 128K, a +3 and a Pentagon, the 128K ones on all but the 48K. Then
'roomy' and 'b128' from WAVs at 44.1 kHz (--rate-cd) and 48 kHz (the default); 'roomy' with 2 ms of silence in its A1 block, which
must stop the loader at its HALT with interrupts off and a red border; and 'b128' on a 48K, which must
stop at RST 8 with error 4 (Out of memory).

    python3 test/test_tapes.py [--exe ./sna2digitaltape] [-j N]       # a minute or two
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from z80 import Z80                                     # noqa: E402

EXE = HERE.parent / 'sna2digitaltape'
CLOCK = 3_500_000
CLOCKS = {'48k': 3_500_000, '128k': 3_546_900, 'plus3': 3_546_900, 'pentagon': 3_500_000}
KINDS48 = ('roomy', 'tight', 'full', 'noise', 'lownoise', 'sna')
KINDS128 = ('b128', 'shadow', 'bank5', 'pent', 'lock48')
KINDS = KINDS48 + KINDS128
BANK = 16384
PROG = 23755                                    # where LOAD puts a BASIC program on every model
OUT_OF_MEMORY = 3
REGS = ('a', 'f', 'b', 'c', 'd', 'e', 'h', 'l', 'a_', 'f_', 'b_', 'c_', 'd_', 'e_', 'h_', 'l_',
        'ix', 'iy', 'sp', 'pc', 'i', 'r', 'im', 'iff1')


# ----------------------------------------------------------------------------- snapshots

class Snap:
    def __init__(self, ram, banks=None, p7ffd=None, p1ffd=None, ay=None, pentagon=False, **regs):
        self.ram, self.banks, self.p7ffd, self.p1ffd, self.ay = bytearray(ram), banks, p7ffd, p1ffd, ay
        self.pentagon, self.r = pentagon, dict(regs)
        self.sp, self.pc = regs['sp'], regs['pc']


def snap128(banks, p7ffd, **kw):
    banks = {b: bytes(banks[b]) for b in range(8)}
    return Snap(banks[5] + banks[2] + banks[p7ffd & 7], banks, p7ffd, **kw)


def regs(rnd, **kw):
    r = {k: rnd.randrange(256) for k in ('a', 'f', 'b', 'c', 'd', 'e', 'h', 'l', 'a_', 'f_', 'b_', 'c_',
                                         'd_', 'e_', 'h_', 'l_', 'i', 'r')}
    r.update(ix=rnd.randrange(65536), iy=0x5c3a, im=1, iff1=1, iff2=1, border=rnd.randrange(8))
    r.update(kw)
    return r


def screen(rnd, busy):
    """A screen: text-like pixels on rows 2-21 in white on blue; the top and bottom two rows blank
    in one colour, or (busy) pixels everywhere in contrasting colours."""
    scr = bytearray(6912)
    for a in range(6144):
        y = (a >> 5 & 0xc0) | (a >> 8 & 7) | (a >> 2 & 0x38)
        if busy or 16 <= y < 176:
            scr[a] = rnd.choice((0, 0x3c, 0x42, 0x7e, 0x18, rnd.randrange(256)))
    for k in range(768):
        scr[6144 + k] = 0o17 if busy or 2 <= k // 32 < 22 else 0o55
    if busy:
        for k in range(768):
            scr[6144 + k] = rnd.choice((0o17, 0o71, 0o12, 0o160))
    return scr


def code_like(rnd, n):
    """Bytes that pack a little, as code and tables do: no runs of one value."""
    out, ops = bytearray(), [bytes(rnd.randrange(256) for _ in range(rnd.randrange(2, 6))) for _ in range(300)]
    while len(out) < n:
        out += rnd.choice(ops) if rnd.random() < 0.6 else bytes([rnd.randrange(256)])
    for i in range(1, n):                       # break runs
        if out[i] == out[i - 1]:
            out[i] ^= 0x55
    return out[:n]


def synthetic(kind):
    rnd = random.Random(kind)
    if kind in KINDS128:
        return synthetic128(kind, rnd)
    ram = bytearray(49152)
    if kind in ('roomy', 'sna'):
        ram[:6912] = screen(rnd, False)
        ram[0x1b00:0x6000] = code_like(rnd, 0x6000 - 0x1b00)
        ram[0xa000:] = code_like(rnd, 0x2000)   # $E000-$FFFF; $A000-$DFFF zeros
        r = regs(rnd, sp=0 if kind == 'sna' else 0x6000 + 0x4000, pc=0x8123)
    elif kind == 'tight':
        ram[:6912] = screen(rnd, False)
        ram[0x1b00:] = code_like(rnd, 49152 - 0x1b00)
        r = regs(rnd, sp=0xbe00, pc=0x9a00, im=2, iff1=0, iff2=0, i=0x80)
    elif kind == 'noise':
        ram[:] = bytes(rnd.randrange(256) for _ in range(49152))
        ram[0x5000:0x5480] = bytes(0x480)       # $9000-$947F
        r = regs(rnd, sp=0xc000, pc=0x9000, im=1, iff1=1, iff2=0)
    elif kind == 'lownoise':
        ram[:0x8000] = bytes(rnd.randrange(256) for _ in range(0x8000))
        ram[0x8000:] = code_like(rnd, 0x4000)
        ram[0x4000:0x4800] = bytes(0x800)       # $8000-$87FF, for X and R
        r = regs(rnd, sp=0xfe00, pc=0xd000)
    else:                                       # full
        ram[:6912] = screen(rnd, True)
        ram[0x1b00:] = code_like(rnd, 49152 - 0x1b00)
        r = regs(rnd, sp=0x7f00, pc=0x6000)
    return Snap(ram, **r)


def synthetic128(kind, rnd):
    banks = {b: bytearray(BANK) for b in range(8)}
    banks[5][:6912] = screen(rnd, False)
    banks[5][0x1b00:0x3000] = code_like(rnd, 0x3000 - 0x1b00)
    banks[2][:0x2800] = code_like(rnd, 0x2800)           # $A800-$BFFF zeros
    banks[0][:] = code_like(rnd, BANK)
    banks[3][:] = bytes(rnd.randrange(256) for _ in range(BANK))
    banks[4][:0x3000] = code_like(rnd, 0x3000)
    banks[6][0x2000:0x2400] = code_like(rnd, 0x400)
    banks[7][:6912] = screen(rnd, True)
    banks[7][6912:] = code_like(rnd, BANK - 6912)
    ay, pentagon = None, False
    if kind == 'b128':
        p7ffd, r = 0x14, regs(rnd, sp=0xff00, pc=0xc100)
        ay = ([rnd.randrange(256) for _ in range(16)], 7)
    elif kind == 'shadow':
        p7ffd, r = 0x2f, regs(rnd, sp=0x9000, pc=0xd000, im=2, iff1=0, iff2=0, i=0xfe)
    elif kind == 'bank5':
        p7ffd, r = 0x15, regs(rnd, sp=0xf000, pc=0xc200)  # SP in bank 5, seen at $C000
    elif kind == 'pent':
        p7ffd, r = 0x13, regs(rnd, sp=0xbf00, pc=0xc180, iff1=0, iff2=0)
        ay, pentagon = ([rnd.randrange(256) for _ in range(16)], 14), True
    else:                                       # lock48
        p7ffd, r = 0x30, regs(rnd, sp=0xff00, pc=0xc100)
        banks[0][0x2000:0x3000] = bytes(0x1000)
    return snap128(banks, p7ffd, ay=ay, pentagon=pentagon, **r)


def write_sna(s, path):
    """A .sna of the state: a 48K's PC pushed below SP (into s.ram, as the file has it); a 128K's after
    the third bank."""
    r = s.r
    sp = s.sp if s.banks else (s.sp - 2) & 0xffff
    h = bytes([r['i'], r['l_'], r['h_'], r['e_'], r['d_'], r['c_'], r['b_'], r['f_'], r['a_'],
               r['l'], r['h'], r['e'], r['d'], r['c'], r['b'], r['iy'] & 255, r['iy'] >> 8,
               r['ix'] & 255, r['ix'] >> 8, r['iff2'] << 2, r['r'], r['f'], r['a'], sp & 255, sp >> 8,
               r['im'], r['border']])
    if s.banks:
        p = s.p7ffd & 7
        body = (s.banks[5] + s.banks[2] + s.banks[p] + bytes([s.pc & 255, s.pc >> 8, s.p7ffd, 0])
                + b''.join(s.banks[b] for b in (0, 1, 3, 4, 6, 7) if b != p))
    else:
        s.ram[sp - 0x4000:sp - 0x4000 + 2] = bytes([s.pc & 255, s.pc >> 8])
        body = s.ram
    Path(path).write_bytes(h + bytes(body))


def write_z80(s, path):
    """A version 3 .z80 of the state, every page as it is: 48K (hardware 0), 128K (4), +3 (7) or
    Pentagon 128 (9)."""
    r = s.r
    h = bytearray(87 if s.p1ffd is not None else 86)
    h[0:6] = bytes([r['a'], r['f'], r['c'], r['b'], r['l'], r['h']])
    h[8:13] = bytes([s.sp & 255, s.sp >> 8, r['i'], r['r'] & 0x7f, r['r'] >> 7 | r['border'] << 1])
    h[13:30] = bytes([r['e'], r['d'], r['c_'], r['b_'], r['e_'], r['d_'], r['l_'], r['h_'], r['a_'], r['f_'],
                      r['iy'] & 255, r['iy'] >> 8, r['ix'] & 255, r['ix'] >> 8, r['iff1'], r['iff2'], r['im']])
    hw = 0 if not s.banks else 9 if s.pentagon else 4 if s.p1ffd is None else 7
    h[30:35] = bytes([len(h) - 32, 0, s.pc & 255, s.pc >> 8, hw])
    h[35] = s.p7ffd if s.banks else 0
    if s.ay:
        h[37] = 4
        h[38], h[39:55] = s.ay[1], bytes(s.ay[0])
    if s.p1ffd is not None:
        h[86] = s.p1ffd
    pages = ({b + 3: s.banks[b] for b in range(8)} if s.banks else
             {8: s.ram[:BANK], 4: s.ram[BANK:2 * BANK], 5: s.ram[2 * BANK:]})
    Path(path).write_bytes(bytes(h) + b''.join(b'\xff\xff' + bytes([pg]) + bytes(d) for pg, d in pages.items()))


# ----------------------------------------------------------------------------- the tape

def read_tzx(data):
    """[('rom', payload, pause ms, timing) | ('pulses', [T]) | ('pause', ms)]: the blocks the program
    writes."""
    if data[:8] != b'ZXTape!\x1a':
        raise ValueError('not a TZX')
    out, i = [], 10
    while i < len(data):
        kind = data[i]
        i += 1
        if kind == 0x11:
            t = struct.unpack('<HHHHHHBH', data[i:i + 15])
            n = int.from_bytes(data[i + 15:i + 18], 'little')
            out.append(('rom', data[i + 18:i + 18 + n], t[7], t))
            i += 18 + n
        elif kind == 0x13:
            n = data[i]
            out.append(('pulses', list(struct.unpack(f'<{n}H', data[i + 1:i + 1 + 2 * n]))))
            i += 1 + 2 * n
        elif kind == 0x20:
            out.append(('pause', struct.unpack('<H', data[i:i + 2])[0]))
            i += 2
        else:
            raise ValueError(f'TZX block {kind:#x}')
    return out


def rom_part(blocks):
    """The BASIC program, from the header and data blocks, checked; and the pause after it, ms."""
    roms = [b for b in blocks if b[0] == 'rom']
    if len(roms) != 2:
        raise ValueError(f'{len(roms)} ROM blocks, not a header and a program')
    (_, hdr, _, _), (_, data, pause, _) = roms
    for blk in (hdr, data):
        c = 0
        for v in blk:
            c ^= v
        if c:
            raise ValueError('a ROM block with a bad checksum')
    if hdr[0] != 0 or hdr[1] != 0 or len(hdr) != 19 or data[0] != 0xff:
        raise ValueError('not a BASIC header and its data')
    prog = data[1:-1]
    length, line, vars_at = struct.unpack('<HHH', hdr[12:18])
    if length != len(prog) or vars_at != len(prog) or line != 2:
        raise ValueError('the header does not match the program')
    if prog[:2] != b'\x00\x01' or prog[4] != 0xea:
        raise ValueError('line 1 is not a REM')
    return prog, pause


def a1_edges(blocks, pause, clock):
    """The A1 part's edges in T at the machine's clock, from the end of the BASIC block: the pause,
    then each pulse, each pause as one long pulse."""
    k = clock / CLOCK
    started = False
    t = pause * CLOCK / 1000 * k
    edges = [t]
    for b in blocks:
        if b[0] == 'rom':
            continue
        started = True
        if b[0] == 'pulses':
            for p in b[1]:
                t += p * k
                edges.append(t)
        elif started:
            t += b[1] * CLOCK / 1000 * k
            edges.append(t)
    return edges, t + 0.05 * clock


def wav_edges(path, blocks, clock):
    """The A1 part's edges from the WAV, as a comparator with hysteresis sees it, each at the zero
    crossing before it, in T from the end of the BASIC block."""
    raw = Path(path).read_bytes()
    rate = struct.unpack('<I', raw[24:28])[0]
    n = struct.unpack('<I', raw[40:44])[0] // 2
    x = struct.unpack(f'<{n}h', raw[44:44 + 2 * n])
    # where the A1 part starts: each ROM block is rendered with 2 ms before and after, then its pause
    start = 0
    roms = [b for b in blocks if b[0] == 'rom']
    for _, payload, pause, (pilot, s1, s2, zero, one, npilot, _, _) in roms:
        tt = pilot * npilot + s1 + s2 + sum(2 * (one if v >> b & 1 else zero) for v in payload for b in range(8))
        start += int(0.002 * rate + tt * rate / CLOCK + 0.002 * rate) + 1 + int(pause * rate / 1000)
    start -= int(roms[-1][2] * rate / 1000)                 # the end of the BASIC block
    th, state, edges = 0.15 * 16384, 0, []
    for i in range(start, n):
        v = x[i]
        if (v > th and state <= 0) or (v < -th and state >= 0):
            up = v > 0
            j = i
            while j > start and (x[j - 1] > 0) == up and x[j - 1] != 0:
                j -= 1
            a, b = x[j - 1], x[j]                           # the crossing between j - 1 and j
            f = a / (a - b) if a != b else 0
            edges.append(((j - 1 + f) - start) / rate * clock)
            state = 1 if up else -1
    return edges, edges[-1] + 0.05 * clock


class Ear:
    """port_in: bit 6 of an even port follows the edge list."""

    def __init__(self, edges):
        self.edges, self.i = edges, 0

    def __call__(self, port, t):
        if port & 1:
            return 0xff
        edges, i, n = self.edges, self.i, len(self.edges)
        while i < n and edges[i] <= t:
            i += 1
        self.i = i
        return 0xbf | ((i & 1) << 6)


class Paging:
    """port_out: $7FFD (as the machine decodes it) pages a bank's own copy in at $C000, and locks;
    $1FFD on a +3, the border and the AY's registers are kept."""

    def __init__(self, cpu, machine):
        self.cpu, self.machine = cpu, machine
        self.banks = {b: bytearray(BANK) for b in range(8)}
        self.cur, self.locked, self.p7ffd, self.p1ffd = 0, False, None, None
        self.ay, self.sel = [None] * 16, None
        self.border = []

    def __call__(self, port, v, t):
        m = self.machine
        if not port & 1:
            self.border.append(v & 7)
        is7ffd = (m in ('128k', 'pentagon') and port & 0x8002 == 0) or (m == 'plus3' and port & 0xc002 == 0x4000)
        if is7ffd and not self.locked:
            self.page(v & 7)
            self.p7ffd, self.locked = v, bool(v & 0x20)
        if m == 'plus3' and port & 0xf002 == 0x1000:
            self.p1ffd = v
        if m != '48k' and port & 0xc002 == 0xc000:
            self.sel = v & 15
        elif m != '48k' and port & 0xc002 == 0x8000 and self.sel is not None:
            self.ay[self.sel] = v

    def page(self, b):
        mem = self.cpu.mem
        if self.cur not in (2, 5):
            self.banks[self.cur][:] = mem[0xc000:]
        mem[0xc000:] = mem[0x4000:0x8000] if b == 5 else mem[0x8000:0xc000] if b == 2 else self.banks[b]
        self.cur = b

    def bank(self, b):
        mem = self.cpu.mem
        if b in (2, 5):
            return mem[0x4000:0x8000] if b == 5 else mem[0x8000:0xc000]
        return mem[0xc000:] if b == self.cur else self.banks[b]


def span(report, name):
    m = re.search(rf'^{name}: ([0-9a-f]{{4}})-([0-9a-f]{{4}})', report, re.M)
    return int(m.group(1), 16), int(m.group(2), 16) + 1


# ----------------------------------------------------------------------------- a job

def run(job):
    try:
        return check(*job)
    except Exception as e:                      # noqa: BLE001 - one job's failure, reported
        return f'{job[0]}, {job[1]}, {job[2]}', False, f'{type(e).__name__}: {e}'.strip()


def check(kind, machine, how, exe):
    snap = synthetic(kind)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ('s.sna' if kind in ('sna', 'shadow') else 's.z80')
        (write_sna if path.suffix == '.sna' else write_z80)(snap, path)
        tape = Path(tmp) / ('t.wav' if how.startswith('wav') else 't.tzx')
        extra = ['--rate-cd'] if how == 'wav44100' else []          # 48 kHz is the default
        r = subprocess.run([exe, str(path), '-o', str(tape), '--quick', '--name', kind] + extra,
                           capture_output=True, text=True)
        if r.returncode:
            return f'{kind}, {machine}, {how}', False, r.stderr.strip()
        report = r.stdout
        if how.startswith('wav') and struct.unpack('<I', tape.read_bytes()[24:28])[0] != int(how[3:]):
            return f'{kind}, {machine}, {how}', False, 'the WAV is not at the expected rate'
        if how.startswith('wav'):
            tzx = Path(tmp) / 't.tzx'
            subprocess.run([exe, str(path), '-o', str(tzx), '--quick', '--name', kind], check=True,
                           capture_output=True)
            blocks = read_tzx(tzx.read_bytes())
        else:
            blocks = read_tzx(tape.read_bytes())
        prog, pause = rom_part(blocks)
        clock = CLOCKS[machine]
        if how.startswith('wav'):
            edges, end = wav_edges(tape, blocks, clock)
        else:
            edges, end = a1_edges(blocks, pause, clock)
    tape48 = re.search('^snapshot: 48K', report, re.M) is not None
    nblocks = re.search('^blocks: (.*)$', report, re.M).group(1).count(' bytes at ')
    x0, x1 = span(report, 'loader X')
    t0, t1 = span(report, 'T')
    r0, r1 = span(report, 'R')
    damaged = 'note: the fill of R' in report
    if how == 'dropout':                        # 2 ms of silence in the middle of the first A1 block
        n = 0
        for b in blocks[2:]:
            if b[0] != 'pulses':
                break
            n += len(b[1])
        mid = edges[1 + n // 2]
        gap = [e for e in edges if mid <= e < mid + 0.002 * clock]
        edges = [e for e in edges if e not in gap[:len(gap) // 2 * 2]]
    name = (f'{kind}, {machine}, {how}: {"48K" if tape48 else "128K"} tape'
            + (', R in the screen' if damaged else '') + f', {nblocks} A1 blocks')

    # LOAD has put the program at PROG; RANDOMIZE USR calls line 1's code with BC = its address
    cpu = Z80(port_in=Ear(edges), machine=machine)
    cpu.port_out = paging = Paging(cpu, machine)
    cpu.mem[PROG:PROG + len(prog)] = prog
    cpu.pc = PROG + 5
    cpu.b, cpu.c = cpu.pc >> 8, cpu.pc & 255
    cpu.sp, cpu.iy, cpu.iff1, cpu.iff2, cpu.im = 0x7ff0, 0x5c3a, True, True, 1
    jp = t1 - 11                                # T's JP PC
    limit = int(end) + 5 * clock
    if how == 'dropout':
        cpu.run(frozenset({jp}), limit)
        ok = cpu.mem[cpu.pc] == 0x76 and x0 <= cpu.pc < x1 and not cpu.iff1 and paging.border[-1:] == [2]
        return name, ok, f'PC {cpu.pc:04x}, border {paging.border[-1:]}' + (
            ', the HALT after a failed block' if ok else '')
    if how == 'no128':
        stop = cpu.run(frozenset({jp, 0x0008}), limit)
        err = cpu.mem[cpu.mem[cpu.sp] | cpu.mem[cpu.sp + 1] << 8]
        ok = stop == 0x0008 and err == OUT_OF_MEMORY
        return name, ok, f'stopped at {stop}, error {err}' + (': RST 8, 4 Out of memory' if ok else '')
    while True:
        stop = cpu.run(frozenset({jp}), limit)
        if stop == jp and cpu.mem[jp] == 0xc3 and cpu.t > end * 0.5:
            break
        if stop != jp:
            return name, False, f'stopped at {stop}, PC {cpu.pc:04x}, {cpu.t / clock:.1f} s'
        cpu.run(frozenset(), cpu.t + 1)        # T's address ran early, in another stage: go on
    cpu.run(frozenset(), cpu.t + 1)            # the JP
    secs = cpu.t / clock
    got = {k: getattr(cpu, k) for k in REGS}
    got.update(iff1=int(cpu.iff1))
    want = {k: snap.r[k] for k in REGS}
    bad = [f'{k} {got[k]:x} not {want[k]:x}' for k in REGS if got[k] != want[k]]
    left = set(range(t0, t1)) | (set(range(r0, r1)) if damaged else set())
    if not tape48:
        pb = snap.p7ffd & 7
        where = {5: 0x4000, 2: 0x8000, pb: 0xc000} if pb not in (2, 5) else {5: 0x4000, 2: 0x8000}
        for b in range(8):
            base = where.get(b)
            diff = [k for k in range(BANK) if paging.bank(b)[k] != snap.banks[b][k]
                    and (base is None or base + k not in left)]
            if diff:
                bad.append(f'bank {b}: {len(diff)} bytes differ, first at {diff[0]:04x}')
        if paging.p7ffd != snap.p7ffd or paging.cur != pb:
            bad.append(f'$7FFD {paging.p7ffd}, bank {paging.cur} at $C000')
        rom = snap.p1ffd & 4 if snap.p1ffd is not None else snap.p7ffd >> 2 & 4
        if machine == 'plus3' and paging.p1ffd != rom:
            bad.append(f'$1FFD {paging.p1ffd}')
    else:
        diff = [a for a in range(0x4000, 0x10000) if cpu.mem[a] != snap.ram[a - 0x4000] and a not in left]
        if diff:
            bad.append(f'{len(diff)} bytes differ, first at {diff[0]:04x}')
        if machine != '48k' and (paging.cur != 0 or not paging.locked):
            bad.append(f'bank {paging.cur} at $C000, {"" if paging.locked else "not "}locked')
    if snap.ay and machine != '48k' and (paging.ay != list(snap.ay[0]) or paging.sel != snap.ay[1]):
        bad.append(f'AY {paging.ay}, {paging.sel}')
    return name, not bad, f'{secs:.1f} s' + ('' if not bad else ': ' + '; '.join(bad))


def main():
    args, opt = sys.argv[1:], {'--exe': str(EXE), '-j': None}
    while args[:1] and args[0] in opt:
        opt[args[0]], args = args[1], args[2:]
    if args:
        sys.exit(__doc__)
    exe = str(Path(opt['--exe']).resolve())
    jobs = [(k, m, 'tzx') for k in KINDS48 + ('lock48',) for m in ('48k', '128k', 'plus3', 'pentagon')]
    jobs += [(k, m, 'tzx') for k in KINDS128[:-1] for m in ('128k', 'plus3', 'pentagon')]
    jobs += [('roomy', '48k', 'wav44100'), ('roomy', 'pentagon', 'wav48000'), ('b128', '128k', 'wav44100'),
             ('b128', 'plus3', 'wav48000'), ('roomy', '48k', 'dropout'), ('b128', '48k', 'no128')]
    jobs = [j + (exe,) for j in jobs]
    with ProcessPoolExecutor(int(opt['-j']) if opt['-j'] else os.cpu_count()) as pool:
        results = list(pool.map(run, jobs))
    failed = 0
    for name, ok, detail in results:
        failed += not ok
        print(('ok   ' if ok else 'FAIL ') + name + '  ' + detail)
    print(f'{len(results) - failed}/{len(results)} passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
