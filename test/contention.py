"""ZX Spectrum memory and I/O contention for z80.py.

Use it through z80.py:  Z80(memory, port_in, port_out, machine='48k')  returns an
instance of a Z80 subclass built here.  machine is one of

  '48k'       frame 69888 T (224 x 312), delays 6,5,4,3,2,1,0,0 from T 14335,
              $4000-$7FFF contended, MREQ + internal + I/O contention.
  '128k'      (+2) frame 70908 T (228 x 311), same pattern from T 14361.  $4000-$7FFF
              and $C000-$FFFF when an odd bank (1,3,5,7) is paged there.  As 48K
              otherwise.  OUT to $7FFD (A15=0, A1=0) pages $C000 (bits 0-2) and locks
              (bit 5).
  'plus3'     (+2A/+3) frame 70908 T, delays 1,0,7,6,5,4,3,2 from T 14365.  Banks 4-7
              contended ($4000 always, $C000 with bank 4-7).  Only MREQ cycles (opcode
              fetches, memory reads and writes) are contended: no contention of the
              internal "address on the bus" T-states, no I/O contention.  $7FFD decoded
              as A15=0, A14=1, A1=0, so $1FFD writes do nothing.
  'pentagon'  frame 71680 T (224 x 320), no contention: the plain fast core.

Aliases: '48', '128', '+2', '+2a', '+3', 'plus2a'.  A dict with the keys of MACHINES
defines a custom model (tests use one with an all-zero pattern).

Timing model (the standard Sinclair/Fuse tables)
------------------------------------------------
Every machine cycle that puts an address on the bus is listed per instruction (for
example `JR e` taken: pc:4, pc+1:3, pc+1:1 x5).  A cycle at a contended address first
waits delay[phase] T-states, phase = (t + frame_offset) % frame being the T-state at
which the cycle starts; delay[] is the pattern above over 128 T of each of the 192
display lines and 0 elsewhere.  "ir:1" cycles (the IR register pair on the bus) are
contended when I points into contended memory.  I/O (high byte contended = the port's
high byte as an address is contended memory, so on 128K also $C0-$FF with an odd bank):

    high byte    A0 = 0 (ULA)    A0 = 1
    no           N:1, C:3        N:4
    yes          C:1, C:3        C:1, C:1, C:1, C:1

Conventions
-----------
* cpu.t includes every delay.  cpu.frame_offset (int, default 0) sets the phase:
  T-state t of the CPU is T-state (t + frame_offset) % frame of the frame (0 = the
  interrupt).  Read once per run() call, so change it between runs, not inside a
  port callback.
* port_in(port, t) / port_out(port, value, t): t is the T-state at the END of the
  instruction including all its delays, as in the plain core.  For IN A,(n) and
  IN r,(C) the I/O cycle is the last one, so this is the end of the (contended) I/O
  cycle; the delays before the sampling are all included.  For the repeating block I/O
  instructions it is the end of the iteration, as in the plain core.
* cpu.bank_c000 (0-7) is the RAM bank number paged at $C000; set it directly or by an
  OUT to $7FFD.  Only the contention follows it: memory stays a flat 64 KB.
  cpu.port_7ffd holds the last value written, cpu.paging_locked the lock.
* cpu.frame is the frame length.
"""

import re

MACHINES = {
    '48k': dict(line=224, lines=312, first=14335, pattern=(6, 5, 4, 3, 2, 1, 0, 0),
                internal=True, io=True, page=None, banks=()),
    '128k': dict(line=228, lines=311, first=14361, pattern=(6, 5, 4, 3, 2, 1, 0, 0),
                 internal=True, io=True, page=(0x8002, 0x0000), banks=(1, 3, 5, 7)),
    'plus3': dict(line=228, lines=311, first=14365, pattern=(1, 0, 7, 6, 5, 4, 3, 2),
                  internal=False, io=False, page=(0xC002, 0x4000), banks=(4, 5, 6, 7)),
    'pentagon': dict(line=224, lines=320, first=None, pattern=None,
                     internal=False, io=False, page=None, banks=()),
}
ALIASES = {'48': '48k', '128': '128k', '+2': '128k', 'plus2': '128k', '+2a': 'plus3',
           'plus2a': 'plus3', '+3': 'plus3', '+2a/+3': 'plus3'}

MARGIN = 1024   # delay table extends past the frame end: u never wraps inside an instruction


def delay_table(spec):
    frame = spec['line'] * spec['lines']
    d = bytearray(frame + MARGIN)
    if spec['pattern'] is not None:
        pat = spec['pattern']
        for y in range(192):
            base = spec['first'] + y * spec['line']
            for x in range(128):
                d[(base + x) % frame] = pat[x & 7]
    d[frame:] = d[:MARGIN]
    return bytes(d)


# --------------------------------------------------------------------------
# cycle lists
# --------------------------------------------------------------------------
# ('m', addr, n): memory cycle of n T (contended at its start)
# ('i', addr, k): k single internal T-states with addr on the bus
# ('io', portexpr): I/O cycle (4 T nominal)
# Addresses are expressions over prologue captures:
#   q = cpu.pc at handler entry (byte after the last opcode fetched), qh/qd/qb = HL/DE/BC,
#   qs = SP, qn = the 16-bit operand at q, ad = body's own (HL)/(IX+d) address,
#   IR = the IR pair (contended iff I is).

P0, P1 = "q", "((q+1)&65535)"
SP0, SP1, SPm1, SPm2 = "qs", "((qs+1)&65535)", "((qs-1)&65535)", "((qs-2)&65535)"
NN0, NN1 = "qn", "((qn+1)&65535)"
HL, DE, BC, AD, IR = "qh", "qd", "qb", "ad", "IR"

CAPTURES = [("q", "q=cpu.pc"), ("qh", "qh=(cpu.h<<8)|cpu.l"), ("qd", "qd=(cpu.d<<8)|cpu.e"),
            ("qb", "qb=(cpu.b<<8)|cpu.c"), ("qs", "qs=cpu.sp"),
            ("qn", "qn=mem[q]|(mem[(q+1)&65535]<<8)")]


def M(a, n=3):
    return ('m', a, n)


def I(a, k):
    return ('i', a, k)


def is_hl_op(op):
    """unprefixed op that uses (HL) (becomes (IX+d) under DD/FD)"""
    if op in (0x34, 0x35, 0x36):
        return True
    if 0x40 <= op < 0x80 and op != 0x76:
        return (op & 7) == 6 or ((op >> 3) & 7) == 6
    if 0x80 <= op < 0xC0:
        return (op & 7) == 6
    return False


def spec_main(op, X):
    """{nominal T returned by the body: cycles after the opcode M1}"""
    if is_hl_op(op):
        if op in (0x34, 0x35):
            if X:
                return {23: [M(P0), I(P0, 5), M(AD), I(AD, 1), M(AD)]}
            return {11: [M(AD), I(AD, 1), M(AD)]}
        if op == 0x36:
            if X:
                return {19: [M(P0), M(P1), I(P1, 2), M(AD)]}
            return {10: [M(P0), M(AD)]}
        if X:
            return {19: [M(P0), I(P0, 5), M(AD)]}
        return {7: [M(AD)]}
    if op & 0xCF == 0x01:
        s = {10: [M(P0), M(P1)]}
    elif op & 0xC7 == 0x03:
        s = {6: [I(IR, 2)]}
    elif op & 0xCF == 0x09:
        s = {11: [I(IR, 7)]}
    elif op in (0x02, 0x0A):
        s = {7: [M(BC)]}
    elif op in (0x12, 0x1A):
        s = {7: [M(DE)]}
    elif op & 0xC7 == 0x06:
        s = {7: [M(P0)]}
    elif op == 0x10:
        s = {13: [I(IR, 1), M(P0), I(P0, 5)], 8: [I(IR, 1), M(P0)]}
    elif op in (0x18, 0x20, 0x28, 0x30, 0x38):
        s = {12: [M(P0), I(P0, 5)], 7: [M(P0)]}
    elif op in (0x22, 0x2A):
        s = {16: [M(P0), M(P1), M(NN0), M(NN1)]}
    elif op in (0x32, 0x3A):
        s = {13: [M(P0), M(P1), M(NN0)]}
    elif 0x40 <= op < 0xC0:
        s = {4: []}
    elif op & 0xC7 == 0xC6:
        s = {7: [M(P0)]}
    elif op & 0xC7 == 0xC0:
        s = {11: [I(IR, 1), M(SP0), M(SP1)], 5: [I(IR, 1)]}
    elif op & 0xC7 == 0xC2 or op == 0xC3:
        s = {10: [M(P0), M(P1)]}
    elif op & 0xC7 == 0xC4 or op == 0xCD:
        s = {17: [M(P0), M(P1), I(P1, 1), M(SPm1), M(SPm2)], 10: [M(P0), M(P1)]}
    elif op & 0xC7 == 0xC7:
        s = {11: [I(IR, 1), M(SPm1), M(SPm2)]}
    elif op == 0xC9 or op & 0xCF == 0xC1:
        s = {10: [M(SP0), M(SP1)]}
    elif op & 0xCF == 0xC5:
        s = {11: [I(IR, 1), M(SPm1), M(SPm2)]}
    elif op == 0xE3:
        s = {19: [M(SP0), M(SP1), I(SP1, 1), M(SP1), M(SP0), I(SP0, 2)]}
    elif op == 0xF9:
        s = {6: [I(IR, 2)]}
    else:
        s = {4: []}
    if X:
        s = {n + 4: c for n, c in s.items()}
    return s


def spec_cb(op):
    if op & 7 != 6:
        return {8: []}
    if op >> 6 == 1:
        return {12: [M(AD), I(AD, 1)]}
    return {15: [M(AD), I(AD, 1), M(AD)]}


SPEC_DDCB = {23: [M(P0), M(P1), I(P1, 2), M(AD), I(AD, 1), M(AD)],
             20: [M(P0), M(P1), I(P1, 2), M(AD), I(AD, 1)]}


def spec_ed(op):
    if op & 0xC7 == 0x42:
        return {15: [I(IR, 7)]}
    if op & 0xC7 == 0x43:
        return {20: [M(P0), M(P1), M(NN0), M(NN1)]}
    if op in (0x47, 0x4F, 0x57, 0x5F):
        return {9: [I(IR, 1)]}
    if op in (0x67, 0x6F):
        return {18: [M(HL), I(HL, 4), M(HL)]}
    if op in (0xA0, 0xA8, 0xB0, 0xB8):
        return {16: [M(HL), M(DE), I(DE, 2)], 21: [M(HL), M(DE), I(DE, 2), I(DE, 5)]}
    if op in (0xA1, 0xA9, 0xB1, 0xB9):
        return {16: [M(HL), I(HL, 5)], 21: [M(HL), I(HL, 5), I(HL, 5)]}
    if op & 0xC7 == 0x45:
        return {14: [M(SP0), M(SP1)]}
    return {8: []}


# --------------------------------------------------------------------------
# code emission
# --------------------------------------------------------------------------

def page(a):
    return "cpu.i>>6" if a == IR else "%s>>14" % a


def emit(cycles, internal, io):
    """source lines that advance u over the cycles"""
    out = []
    const = 0
    for c in cycles:
        k = c[0]
        if k == 'i' and not internal:
            const += c[2]
            continue
        if k == 'io' and not io:
            const += 4
            continue
        if const:
            out.append("u+=%d" % const)
            const = 0
        if k == 'm':
            out.append("if _CP[%s]: u+=_DL[u]" % page(c[1]))
            const = c[2]
        elif k == 'i':
            out.append("if _CP[%s]:" % page(c[1]))
            out += ["    u+=_DL[u]+1"] * c[2]
            out.append("else:")
            out.append("    u+=%d" % c[2])
        else:
            p = c[1]
            out += ["if _CP[%s>>14]:" % p,
                    "    if %s&1:" % p] + ["        u+=_DL[u]+1"] * 4 + [
                    "    else:",
                    "        u+=_DL[u]+1",
                    "        u+=_DL[u]+3",
                    "elif %s&1:" % p,
                    "    u+=4",
                    "else:",
                    "    u+=_DL[u+1]+4"]
    if const:
        out.append("u+=%d" % const)
    return out


def captures(cycles_lists, body=""):
    names = set()
    for cycles in cycles_lists:
        for c in cycles:
            if c[0] in ('m', 'i'):
                names.update(re.findall(r"\b(q[hdbsn]?)\b", c[1]))
    if "qn" in names:
        names.add("q")
    return [line for name, line in CAPTURES if name in names]


RET = re.compile(r"^(\s*)return (\d+)$")


def transform(body, spec, internal, io):
    """prologue + body with every `return N` replaced by the timing of that path"""
    lines = captures(spec.values())
    for ln in body.split("\n"):
        m = RET.match(ln)
        if m:
            ind, n = m.group(1), int(m.group(2))
            if n not in spec:
                raise ValueError("no cycle list for return %d in:\n%s" % (n, body))
            lines += [ind + x for x in emit(spec[n], internal, io)]
            lines.append(ind + "return u")
        else:
            if re.search(r"\breturn\b|cpu\.t\b", ln):
                raise ValueError("unexpected line %r in:\n%s" % (ln, body))
            lines.append(ln)
    return "\n".join(lines)


ABS = "tt=cpu.t\nta=tt+u-(tt+cpu.frame_offset)%_FR"


def paging(portvar, valexpr, page_dec):
    if page_dec is None:
        return ""
    mask, val = page_dec
    return "if %s&%d==%d:\n    cpu._write_7ffd(%s)" % (portvar, mask, val, valexpr)


def io_handlers(z, internal, io, page_dec):
    """hand-written contended IN/OUT handlers: {(table, op): body}"""
    J = z.J
    REGN = z.REGN
    E = lambda cycles: "\n".join(emit(cycles, internal, io))  # noqa: E731
    h = {}
    h[("main", 0xDB)] = J(
        "q=cpu.pc", "v=mem[q]", "cpu.pc=(q+1)&65535", E([M(P0)]),
        "port=(cpu.a<<8)|v", E([('io', 'port')]),
        "f=cpu.port_in",
        "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    cpu.a=f(port,ta)&255",
        "else:\n    cpu.a=255", "return u")
    h[("main", 0xD3)] = J(
        "q=cpu.pc", "v=mem[q]", "cpu.pc=(q+1)&65535", E([M(P0)]),
        "port=(cpu.a<<8)|v", E([('io', 'port')]),
        "f=cpu.port_out",
        "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    f(port,cpu.a,ta)",
        paging("port", "cpu.a", page_dec), "return u")
    for r in range(8):
        setr = "" if r == 6 else "cpu.%s=v" % REGN[r]
        h[("ed", 0x40 + 8 * r)] = J(
            "port=(cpu.b<<8)|cpu.c", E([('io', 'port')]),
            "f=cpu.port_in",
            "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    v=f(port,ta)&255",
            "else:\n    v=255",
            "cpu.f=(cpu.f&1)|SZP35[v]", setr, "return u")
        val = "0" if r == 6 else "cpu.%s" % REGN[r]
        h[("ed", 0x41 + 8 * r)] = J(
            "port=(cpu.b<<8)|cpu.c", E([('io', 'port')]),
            "f=cpu.port_out",
            "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    f(port,%s,ta)" % val,
            paging("port", val, page_dec), "return u")
    ind = lambda s: "\n".join("    " + x for x in s.split("\n"))  # noqa: E731
    for off, inc in ((0x00, 1), (0x08, -1)):
        for rep in (0, 0x10):
            # INI / IND / INIR / INDR: ir:1, IO, hl:3 [, hl:1 x5]
            L = ["hl=(cpu.h<<8)|cpu.l", "b=(cpu.b-1)&255", "port=(cpu.b<<8)|cpu.c",
                 E([I(IR, 1), ('io', 'port'), M("hl")])]
            if rep:
                L.append("if b:\n" + ind(E([I("hl", 5)])))
            L += ["f=cpu.port_in",
                  "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    v=f(port,ta)&255",
                  "else:\n    v=255",
                  "mem[hl]=v", "hl=(hl%+d)&65535" % inc, "k=v+((cpu.c%+d)&255)" % inc,
                  "cpu.h=hl>>8\ncpu.l=hl&255", "cpu.b=b",
                  "cpu.f=SZ35[b]|((v>>6)&2)|(17 if k>255 else 0)|(SZP35[(k&7)^b]&4)"]
            if rep:
                L.append("if b:\n    cpu.pc=(cpu.pc-2)&65535")
            L.append("return u")
            h[("ed", 0xA2 + off + rep)] = J(*L)
            # OUTI / OUTD / OTIR / OTDR: ir:1, hl:3, IO [, bc:1 x5]
            L = ["hl=(cpu.h<<8)|cpu.l", "b=(cpu.b-1)&255", "port=(b<<8)|cpu.c",
                 E([I(IR, 1), M("hl"), ('io', 'port')])]
            if rep:
                L.append("if b:\n" + ind(E([I("port", 5)])))
            L += ["v=mem[hl]", "hl=(hl%+d)&65535" % inc,
                  "f=cpu.port_out",
                  "if f:\n    " + ABS.replace("\n", "\n    ") + "\n    f(port,v,ta)",
                  paging("port", "v", page_dec),
                  "k=v+(hl&255)",
                  "cpu.h=hl>>8\ncpu.l=hl&255", "cpu.b=b",
                  "cpu.f=SZ35[b]|((v>>6)&2)|(17 if k>255 else 0)|(SZP35[(k&7)^b]&4)"]
            if rep:
                L.append("if b:\n    cpu.pc=(cpu.pc-2)&65535")
            L.append("return u")
            h[("ed", 0xA3 + off + rep)] = J(*L)
    return h


def gen_source(z, internal, io, page_dec):
    lines = ["def _build(cpu, mem, main, cb, ed, dd, fd, _CP, _DL, _FR):"]

    def fn(name, args, body):
        lines.append("    def %s(%s):" % (name, args))
        for ln in body.split("\n"):
            lines.append("        " + ln)

    hand = io_handlers(z, internal, io, page_dec)

    def add(tab, tag, op, body, spec):
        key = ("main" if tab == "main" else tab, op)
        if tab == "main" and key in hand:
            body = hand[key]
        elif tab == "ed" and key in hand:
            body = hand[key]
        else:
            body = transform(body, spec, internal, io)
        fn("%s_%02X" % (tag, op), "u", body)
        lines.append("    %s[%d]=%s_%02X" % (tab, op, tag, op))

    for op, body in z.main_ops(None).items():
        add("main", "m", op, body, spec_main(op, None))
    for op, body in z.cb_ops().items():
        add("cb", "c", op, body, spec_cb(op))
    eds = z.ed_ops()
    for op, body in eds.items():
        add("ed", "e", op, body, spec_ed(op))
    for X, tab, tag in (("ix", "dd", "d"), ("iy", "fd", "f")):
        for op, body in z.main_ops(X).items():
            if op in (0xD3, 0xDB):
                raise ValueError("unexpected prefixed I/O op")
            add(tab, tag, op, body, spec_main(op, X))
        fn("%s_CB" % tag, "u", transform(z.ddcb_body(X), SPEC_DDCB, internal, io))
        lines.append("    %s[203]=%s_CB" % (tab, tag))
        fn("%s_pfx" % tag, "u", "\n".join([
            "pc=cpu.pc", "op=mem[pc]", "cpu.pc=(pc+1)&65535", "cpu.rc+=1",
            "if _CP[pc>>14]: u+=_DL[u]",
            "h=%s[op]" % tab,
            "if h is None:\n    return main[op](u+4)",
            "return h(u+4)"]))
        lines.append("    main[%d]=%s_pfx" % (0xDD if X == "ix" else 0xFD, tag))
    fn("m_CB", "u", "pc=cpu.pc\nop=mem[pc]\ncpu.pc=(pc+1)&65535\ncpu.rc+=1\n"
                    "if _CP[pc>>14]: u+=_DL[u]\nreturn cb[op](u+4)")
    lines.append("    main[203]=m_CB")
    fn("m_ED", "u", "pc=cpu.pc\nop=mem[pc]\ncpu.pc=(pc+1)&65535\ncpu.rc+=1\n"
                    "if _CP[pc>>14]: u+=_DL[u]\n"
                    "h=ed[op]\nif h is None:\n    return u+4\nreturn h(u+4)")
    lines.append("    main[237]=m_ED")
    return "\n".join(lines) + "\n"


_builders = {}


def builder(z, internal, io, page_dec):
    key = (id(z), internal, io, page_dec)
    b = _builders.get(key)
    if b is None:
        ns = {"SZ35": z.SZ35, "SZP35": z.SZP35, "INC": z.INC, "DEC": z.DEC,
              "_rot": z._rot, "REGN": z.REGN}
        exec(compile(gen_source(z, internal, io, page_dec), "<z80-contended>", "exec"), ns)
        b = _builders[key] = ns["_build"]
    return b


# --------------------------------------------------------------------------
# CPU classes
# --------------------------------------------------------------------------

_classes = {}


def canonical(machine):
    if isinstance(machine, dict):
        return None
    m = str(machine).lower()
    m = ALIASES.get(m, m)
    if m not in MACHINES:
        raise ValueError("unknown machine %r (one of %s)" % (machine, ", ".join(MACHINES)))
    return m


def machine_class(z, machine):
    """The Z80 subclass for a machine, z being the z80 module."""
    name = canonical(machine)
    if name is not None:
        key = (id(z), name)
        if key in _classes:
            return _classes[key]
        spec = MACHINES[name]
    else:
        spec = dict(MACHINES['48k'], **machine)
        name = spec.get('name', 'custom')
        key = (id(z), tuple(sorted(spec.items())))
        if key in _classes:
            return _classes[key]
    frame = spec['line'] * spec['lines']
    Base = z.Z80

    if spec['pattern'] is None:
        class PlainSpectrum(Base):
            """No contention: the plain core plus the frame/bank attributes."""
            __slots__ = ("bank_c000", "port_7ffd", "paging_locked")
            MACHINE = name

            def _setup(self, memory, main, cb, ed, dd, fd):
                self.bank_c000 = 0
                self.port_7ffd = 0
                self.paging_locked = False
                Base._setup(self, memory, main, cb, ed, dd, fd)
        PlainSpectrum.frame = frame
        cls = PlainSpectrum
    else:
        build = builder(z, spec['internal'], spec['io'], spec['page'])
        DLT = delay_table(spec)
        banks = frozenset(spec['banks'])

        class ContendedSpectrum(Base):
            __slots__ = ("_cp", "_bank", "port_7ffd", "paging_locked")
            MACHINE = name

            def _setup(self, memory, main, cb, ed, dd, fd):
                self._cp = [0, 1, 0, 0]
                self._bank = 0
                self.port_7ffd = 0
                self.paging_locked = False
                build(self, memory, main, cb, ed, dd, fd, self._cp, DLT, frame)

            @property
            def bank_c000(self):
                return self._bank

            @bank_c000.setter
            def bank_c000(self, v):
                self._bank = v & 7
                self._cp[3] = 1 if self._bank in banks else 0

            def _write_7ffd(self, v):
                if self.paging_locked:
                    return
                self.port_7ffd = v
                self.bank_c000 = v & 7
                if v & 32:
                    self.paging_locked = True

            def contended(self, addr):
                """is this address contended now?"""
                return bool(self._cp[(addr & 65535) >> 14])

            def delay(self, t):
                """the delay of a contended cycle starting at CPU T-state t"""
                return DLT[(t + self.frame_offset) % frame]

            def step(self):
                pc = self.pc
                op = self.mem[pc]
                self.pc = (pc + 1) & 65535
                self.rc += 1
                t = self.t
                u = (t + self.frame_offset) % frame
                v = u + DLT[u] if self._cp[pc >> 14] else u
                self.t = t + self.main[op](v + 4) - u

            def run(self, stop_pcs, t_limit):
                """As Z80.run, with contention."""
                mem = self.mem
                main = self.main
                cp = self._cp
                dl = DLT
                t = self.t
                u = (t + self.frame_offset) % frame    # phase of the next instruction
                base = t - u                             # t = base + u
                ulim = t_limit - base
                while True:
                    pc = self.pc
                    if pc in stop_pcs:
                        return pc
                    if u >= ulim:
                        return None
                    self.pc = (pc + 1) & 65535
                    self.rc += 1
                    if cp[pc >> 14]:
                        u = main[mem[pc]](u + dl[u] + 4)
                    else:
                        u = main[mem[pc]](u + 4)
                    if u >= frame:
                        u -= frame
                        base += frame
                        ulim -= frame
                    self.t = base + u
        ContendedSpectrum.frame = frame
        cls = ContendedSpectrum
    cls.__name__ = cls.__qualname__ = "Z80_" + "".join(ch for ch in name if ch.isalnum())
    if key is not None:
        _classes[key] = cls
    return cls
