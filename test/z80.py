"""Cycle-counting Z80 emulator in pure Python (no dependencies).

Design
------
* All 256-entry dispatch tables (unprefixed, CB, ED, DD, FD) hold small
  closures generated once from source templates (exec) and bound to one
  Z80 instance and its memory bytearray.  Each handler returns the total
  number of T-states of the instruction (prefix bytes included).
* The run loop is tight: fetch opcode, bump PC, call handler, add T.
* No interrupts (EI/DI/IM just set iff1/iff2/im), no WAIT.
* Contention: none by default.  Z80(memory, port_in, port_out, machine='48k')
  (or '128k', 'plus3', 'pentagon') returns a subclass from contention.py with exact
  ZX Spectrum memory and I/O contention, cpu.frame_offset (phase of t in the frame)
  and cpu.bank_c000; see contention.py.  The default path is unchanged.

Conventions
-----------
* IN/OUT callbacks: port_in(port16, t) -> int and port_out(port16, value, t).
  `t` is the T-state at the END of the instruction (t at the start of the
  instruction + the instruction's full T-state count).  For repeating block
  instructions (INIR/OTIR...) each iteration is one "instruction" and `t` is
  the end of that iteration (start + 21, or start + 16 on the last one).
  With no port_in callback an IN reads 0xFF; with no port_out OUT is ignored.
* `mem` is bound into the handlers at construction time: modify its
  *contents* (mem[a] = x, mem[0:16384] = rom) but never rebind `cpu.mem`.
* `r` is a property (R is derived from an M1-cycle counter, so the hot loop
  only does one increment).  All other registers are plain int attributes.
* HALT leaves PC on the HALT opcode, sets `halted`; every further step is 4 T.
* Flags: S=0x80 Z=0x40 Y=0x20 H=0x10 X=0x08 P/V=0x04 N=0x02 C=0x01.
  Undocumented bits 3/5 are modelled for the usual cases (result based; BIT,
  CP, LDI, CPI, block IO best effort) but should not be relied on.
  MEMPTR/WZ is not modelled.
"""

# --------------------------------------------------------------------------
# flag tables
# --------------------------------------------------------------------------


def _parity(i):
    return 4 if bin(i).count("1") % 2 == 0 else 0


# S, Y, X from value; Z if zero
SZ35 = [(i & 0xA8) | (0x40 if i == 0 else 0) for i in range(256)]
# same plus P/V = even parity
SZP35 = [SZ35[i] | _parity(i) for i in range(256)]
# flags for INC r / DEC r indexed by the RESULT (carry is preserved by caller)
INC = [SZ35[v] | (16 if (v & 15) == 0 else 0) | (4 if v == 0x80 else 0)
       for v in range(256)]
DEC = [SZ35[v] | 2 | (16 if (v & 15) == 15 else 0) | (4 if v == 0x7F else 0)
       for v in range(256)]

REGN = ["b", "c", "d", "e", "h", "l", None, "a"]


def _rot(kind, v, cf):
    """Shift/rotate helper (slow path, used by DDCB/FDCB): -> (result, flags)."""
    if kind == 0:
        res = ((v << 1) | (v >> 7)) & 255
        c = v >> 7
    elif kind == 1:
        res = ((v >> 1) | (v << 7)) & 255
        c = v & 1
    elif kind == 2:
        res = ((v << 1) | cf) & 255
        c = v >> 7
    elif kind == 3:
        res = (v >> 1) | (cf << 7)
        c = v & 1
    elif kind == 4:
        res = (v << 1) & 255
        c = v >> 7
    elif kind == 5:
        res = (v >> 1) | (v & 128)
        c = v & 1
    elif kind == 6:
        res = ((v << 1) | 1) & 255
        c = v >> 7
    else:
        res = v >> 1
        c = v & 1
    return res, SZP35[res] | c


# --------------------------------------------------------------------------
# source generation
# --------------------------------------------------------------------------

CC = ["not cpu.f&64", "cpu.f&64", "not cpu.f&1", "cpu.f&1",
      "not cpu.f&4", "cpu.f&4", "not cpu.f&128", "cpu.f&128"]

F16 = "pc=cpu.pc\nv=mem[pc]|(mem[(pc+1)&65535]<<8)\ncpu.pc=(pc+2)&65535"
F8 = "pc=cpu.pc\nv=mem[pc]\ncpu.pc=(pc+1)&65535"


def J(*parts):
    return "\n".join(p for p in parts if p)


def alu_body(k):
    """8-bit ALU op k (0 ADD,1 ADC,2 SUB,3 SBC,4 AND,5 XOR,6 OR,7 CP) on A and v."""
    if k in (0, 1):
        cin = "+(cpu.f&1)" if k == 1 else ""
        return J("a=cpu.a",
                 "r=a+v" + cin,
                 "z=r&255",
                 "cpu.f=SZ35[z]|((a^v^z)&16)|(((a^z)&(v^z)&128)>>5)|(r>>8)",
                 "cpu.a=z")
    if k in (2, 3, 7):
        cin = "-(cpu.f&1)" if k == 3 else ""
        if k == 7:
            fl = "cpu.f=(SZ35[z]&192)|(v&40)|2|((a^v^z)&16)|(((a^v)&(a^z)&128)>>5)|((r>>8)&1)"
            store = ""
        else:
            fl = "cpu.f=SZ35[z]|2|((a^v^z)&16)|(((a^v)&(a^z)&128)>>5)|((r>>8)&1)"
            store = "cpu.a=z"
        return J("a=cpu.a", "r=a-v" + cin, "z=r&255", fl, store)
    if k == 4:
        return J("z=cpu.a&v", "cpu.f=SZP35[z]|16", "cpu.a=z")
    if k == 5:
        return J("z=cpu.a^v", "cpu.f=SZP35[z]", "cpu.a=z")
    return J("z=cpu.a|v", "cpu.f=SZP35[z]", "cpu.a=z")


def pget(p, X):
    if p == 0:
        return "((cpu.b<<8)|cpu.c)"
    if p == 1:
        return "((cpu.d<<8)|cpu.e)"
    if p == 2:
        return "((cpu.h<<8)|cpu.l)" if not X else "cpu." + X
    return "cpu.sp"


def pset(p, v, X):
    if p == 0:
        return "cpu.b=(%s)>>8\ncpu.c=(%s)&255" % (v, v)
    if p == 1:
        return "cpu.d=(%s)>>8\ncpu.e=(%s)&255" % (v, v)
    if p == 2:
        if not X:
            return "cpu.h=(%s)>>8\ncpu.l=(%s)&255" % (v, v)
        return "cpu.%s=%s" % (X, v)
    return "cpu.sp=%s" % v


def main_ops(X):
    """Return {opcode: body} for the unprefixed table (X None) or for the
    DD (X='ix') / FD (X='iy') table (only opcodes the prefix changes)."""
    ops = {}

    def tc(base):
        return base + (4 if X else 0)

    def tm(base):  # instruction using (HL) -> (IX+d)
        return base + (12 if X else 0)

    if X:
        ADDR = ("pc=cpu.pc\nd=mem[pc]\ncpu.pc=(pc+1)&65535\n"
                "ad=(cpu.%s+(d^128)-128)&65535" % X)
    else:
        ADDR = "ad=(cpu.h<<8)|cpu.l"

    def rget(r, ixh):
        if r == 6:
            return "mem[ad]"
        if X and ixh and r == 4:
            return "(cpu.%s>>8)" % X
        if X and ixh and r == 5:
            return "(cpu.%s&255)" % X
        return "cpu." + REGN[r]

    def rset(r, v, ixh):
        if r == 6:
            return "mem[ad]=%s" % v
        if X and ixh and r == 4:
            return "cpu.%s=(cpu.%s&255)|(%s<<8)" % (X, X, v)
        if X and ixh and r == 5:
            return "cpu.%s=(cpu.%s&65280)|%s" % (X, X, v)
        return "cpu.%s=%s" % (REGN[r], v)

    if not X:
        ops[0x00] = "return 4"

    for p in range(4):
        if not X or p == 2:
            ops[0x01 + 16 * p] = J(F16, pset(p, "v", X), "return %d" % tc(10))
            ops[0x03 + 16 * p] = J("v=(%s+1)&65535" % pget(p, X), pset(p, "v", X),
                                   "return %d" % tc(6))
            ops[0x0B + 16 * p] = J("v=(%s-1)&65535" % pget(p, X), pset(p, "v", X),
                                   "return %d" % tc(6))
        # ADD HL/IX,rr
        ops[0x09 + 16 * p] = J(
            "hl=" + pget(2, X),
            "v=" + pget(p, X),
            "r=hl+v",
            "cpu.f=(cpu.f&196)|(r>>16)|(((hl^v^r)>>8)&16)|((r>>8)&40)",
            "r&=65535",
            pset(2, "r", X),
            "return %d" % tc(11))

    if not X:
        ops[0x02] = "mem[(cpu.b<<8)|cpu.c]=cpu.a\nreturn 7"
        ops[0x12] = "mem[(cpu.d<<8)|cpu.e]=cpu.a\nreturn 7"
        ops[0x0A] = "cpu.a=mem[(cpu.b<<8)|cpu.c]\nreturn 7"
        ops[0x1A] = "cpu.a=mem[(cpu.d<<8)|cpu.e]\nreturn 7"

    # INC r / DEC r / LD r,n
    for r in range(8):
        if X and r not in (4, 5, 6):
            continue
        if r == 6:
            ops[0x34] = J(ADDR, "v=(mem[ad]+1)&255", "cpu.f=(cpu.f&1)|INC[v]",
                          "mem[ad]=v", "return %d" % tm(11))
            ops[0x35] = J(ADDR, "v=(mem[ad]-1)&255", "cpu.f=(cpu.f&1)|DEC[v]",
                          "mem[ad]=v", "return %d" % tm(11))
            ops[0x36] = J(ADDR, F8, "mem[ad]=v", "return %d" % (19 if X else 10))
        else:
            g = rget(r, True)
            ops[0x04 + 8 * r] = J("v=(%s+1)&255" % g, "cpu.f=(cpu.f&1)|INC[v]",
                                  rset(r, "v", True), "return %d" % tc(4))
            ops[0x05 + 8 * r] = J("v=(%s-1)&255" % g, "cpu.f=(cpu.f&1)|DEC[v]",
                                  rset(r, "v", True), "return %d" % tc(4))
            ops[0x06 + 8 * r] = J(F8, rset(r, "v", True), "return %d" % tc(7))

    if not X:
        ops[0x07] = ("a=cpu.a\nc=a>>7\na=((a<<1)|c)&255\ncpu.a=a\n"
                     "cpu.f=(cpu.f&196)|c|(a&40)\nreturn 4")
        ops[0x0F] = ("a=cpu.a\nc=a&1\na=(a>>1)|(c<<7)\ncpu.a=a\n"
                     "cpu.f=(cpu.f&196)|c|(a&40)\nreturn 4")
        ops[0x17] = ("a=cpu.a\nc=a>>7\na=((a<<1)|(cpu.f&1))&255\ncpu.a=a\n"
                     "cpu.f=(cpu.f&196)|c|(a&40)\nreturn 4")
        ops[0x1F] = ("a=cpu.a\nc=a&1\na=(a>>1)|((cpu.f&1)<<7)\ncpu.a=a\n"
                     "cpu.f=(cpu.f&196)|c|(a&40)\nreturn 4")
        ops[0x08] = ("t=cpu.a\ncpu.a=cpu.a_\ncpu.a_=t\n"
                     "t=cpu.f\ncpu.f=cpu.f_\ncpu.f_=t\nreturn 4")
        ops[0x10] = ("pc=cpu.pc\nd=mem[pc]\nb=(cpu.b-1)&255\ncpu.b=b\n"
                     "if b:\n    cpu.pc=(pc+1+(d^128)-128)&65535\n    return 13\n"
                     "cpu.pc=(pc+1)&65535\nreturn 8")
        ops[0x18] = ("pc=cpu.pc\nd=mem[pc]\ncpu.pc=(pc+1+(d^128)-128)&65535\nreturn 12")
        for c in range(4):
            ops[0x20 + 8 * c] = (
                "pc=cpu.pc\nd=mem[pc]\n"
                "if %s:\n    cpu.pc=(pc+1+(d^128)-128)&65535\n    return 12\n"
                "cpu.pc=(pc+1)&65535\nreturn 7" % CC[c])

    # LD (nn),HL / LD HL,(nn)
    ops[0x22] = J(F16, "hl=" + pget(2, X), "mem[v]=hl&255",
                  "mem[(v+1)&65535]=hl>>8", "return %d" % tc(16))
    ops[0x2A] = J(F16, "w=mem[v]|(mem[(v+1)&65535]<<8)", pset(2, "w", X),
                  "return %d" % tc(16))
    if not X:
        ops[0x27] = J(
            "a=cpu.a", "f=cpu.f", "lo=a&15", "corr=0", "cy=f&1",
            "if (f&16) or lo>9:\n    corr=6",
            "if cy or a>153:\n    corr|=96\n    cy=1",
            "if f&2:\n    h=16 if ((f&16) and lo<6) else 0\n    a=(a-corr)&255",
            "else:\n    h=16 if lo>9 else 0\n    a=(a+corr)&255",
            "cpu.a=a", "cpu.f=SZP35[a]|(f&2)|h|cy", "return 4")
        ops[0x2F] = "a=cpu.a^255\ncpu.a=a\ncpu.f=(cpu.f&197)|18|(a&40)\nreturn 4"
        ops[0x32] = J(F16, "mem[v]=cpu.a", "return 13")
        ops[0x3A] = J(F16, "cpu.a=mem[v]", "return 13")
        ops[0x37] = "cpu.f=(cpu.f&196)|1|(cpu.a&40)\nreturn 4"
        ops[0x3F] = ("f=cpu.f\ncpu.f=(f&196)|((f&1)<<4)|((f&1)^1)|(cpu.a&40)\nreturn 4")

    # LD r,r'
    for op in range(0x40, 0x80):
        d = (op >> 3) & 7
        s = op & 7
        if op == 0x76:
            if not X:
                ops[op] = "cpu.halted=True\ncpu.pc=(cpu.pc-1)&65535\nreturn 4"
            continue
        if d == 6:
            ops[op] = J(ADDR, "mem[ad]=%s" % rget(s, False), "return %d" % tm(7))
        elif s == 6:
            ops[op] = J(ADDR, rset(d, "mem[ad]", False), "return %d" % tm(7))
        elif X:
            if d in (4, 5) or s in (4, 5):
                ops[op] = J("v=" + rget(s, True), rset(d, "v", True), "return 8")
        elif d == s:
            ops[op] = "return 4"
        else:
            ops[op] = "cpu.%s=cpu.%s\nreturn 4" % (REGN[d], REGN[s])

    # ALU A,r / (HL) ; ALU A,n
    for k in range(8):
        for s in range(8):
            if X and s not in (4, 5, 6):
                continue
            if s == 6:
                ops[0x80 + 8 * k + s] = J(ADDR, "v=mem[ad]", alu_body(k),
                                          "return %d" % tm(7))
            else:
                ops[0x80 + 8 * k + s] = J("v=" + rget(s, True), alu_body(k),
                                          "return %d" % tc(4))
        if not X:
            ops[0xC6 + 8 * k] = J(F8, alu_body(k), "return 7")

    if not X:
        for c in range(8):
            ops[0xC0 + 8 * c] = (
                "if %s:\n    sp=cpu.sp\n    cpu.pc=mem[sp]|(mem[(sp+1)&65535]<<8)\n"
                "    cpu.sp=(sp+2)&65535\n    return 11\nreturn 5" % CC[c])
            ops[0xC2 + 8 * c] = (
                "pc=cpu.pc\nif %s:\n    cpu.pc=mem[pc]|(mem[(pc+1)&65535]<<8)\n"
                "else:\n    cpu.pc=(pc+2)&65535\nreturn 10" % CC[c])
            ops[0xC4 + 8 * c] = (
                "pc=cpu.pc\nif %s:\n"
                "    v=mem[pc]|(mem[(pc+1)&65535]<<8)\n    pc=(pc+2)&65535\n"
                "    sp=(cpu.sp-2)&65535\n    mem[sp]=pc&255\n"
                "    mem[(sp+1)&65535]=pc>>8\n    cpu.sp=sp\n    cpu.pc=v\n"
                "    return 17\n"
                "cpu.pc=(pc+2)&65535\nreturn 10" % CC[c])
            ops[0xC7 + 8 * c] = (
                "pc=cpu.pc\nsp=(cpu.sp-2)&65535\nmem[sp]=pc&255\n"
                "mem[(sp+1)&65535]=pc>>8\ncpu.sp=sp\ncpu.pc=%d\nreturn 11" % (8 * c))
        ops[0xC3] = "pc=cpu.pc\ncpu.pc=mem[pc]|(mem[(pc+1)&65535]<<8)\nreturn 10"
        ops[0xC9] = ("sp=cpu.sp\ncpu.pc=mem[sp]|(mem[(sp+1)&65535]<<8)\n"
                     "cpu.sp=(sp+2)&65535\nreturn 10")
        ops[0xCD] = (
            "pc=cpu.pc\nv=mem[pc]|(mem[(pc+1)&65535]<<8)\npc=(pc+2)&65535\n"
            "sp=(cpu.sp-2)&65535\nmem[sp]=pc&255\nmem[(sp+1)&65535]=pc>>8\n"
            "cpu.sp=sp\ncpu.pc=v\nreturn 17")
        ops[0xD3] = J(F8, "f=cpu.port_out",
                      "if f:\n    f((cpu.a<<8)|v,cpu.a,cpu.t+11)", "return 11")
        ops[0xDB] = J(F8, "f=cpu.port_in",
                      "cpu.a=(f((cpu.a<<8)|v,cpu.t+11)&255) if f else 255", "return 11")
        ops[0xD9] = J(
            "t=cpu.b\ncpu.b=cpu.b_\ncpu.b_=t", "t=cpu.c\ncpu.c=cpu.c_\ncpu.c_=t",
            "t=cpu.d\ncpu.d=cpu.d_\ncpu.d_=t", "t=cpu.e\ncpu.e=cpu.e_\ncpu.e_=t",
            "t=cpu.h\ncpu.h=cpu.h_\ncpu.h_=t", "t=cpu.l\ncpu.l=cpu.l_\ncpu.l_=t",
            "return 4")
        ops[0xEB] = ("t=cpu.d\ncpu.d=cpu.h\ncpu.h=t\n"
                     "t=cpu.e\ncpu.e=cpu.l\ncpu.l=t\nreturn 4")
        ops[0xF3] = "cpu.iff1=False\ncpu.iff2=False\nreturn 4"
        ops[0xFB] = "cpu.iff1=True\ncpu.iff2=True\nreturn 4"

    # POP / PUSH
    for p in range(4):
        if X and p != 2:
            continue
        hi = ["cpu.b", "cpu.d", "cpu.h", "cpu.a"][p]
        lo = ["cpu.c", "cpu.e", "cpu.l", "cpu.f"][p]
        if X:
            hi, lo = "(cpu.%s>>8)" % X, "(cpu.%s&255)" % X
        ops[0xC1 + 16 * p] = J(
            "sp=cpu.sp", "v=mem[sp]|(mem[(sp+1)&65535]<<8)", "cpu.sp=(sp+2)&65535",
            pset(p, "v", X) if p != 3 else "cpu.f=v&255\ncpu.a=v>>8",
            "return %d" % tc(10))
        ops[0xC5 + 16 * p] = J(
            "sp=(cpu.sp-2)&65535", "mem[sp]=%s" % lo,
            "mem[(sp+1)&65535]=%s" % hi, "cpu.sp=sp", "return %d" % tc(11))

    # EX (SP),HL ; JP (HL) ; LD SP,HL
    ops[0xE3] = J("sp=cpu.sp", "lo=mem[sp]", "hi=mem[(sp+1)&65535]",
                  "v=" + pget(2, X),
                  "mem[sp]=v&255", "mem[(sp+1)&65535]=v>>8",
                  pset(2, "(hi<<8)|lo", X), "return %d" % tc(19))
    ops[0xE9] = J("cpu.pc=" + pget(2, X), "return %d" % tc(4))
    ops[0xF9] = J("cpu.sp=" + pget(2, X), "return %d" % tc(6))
    return ops


def cb_ops():
    ops = {}
    rot = {
        0: ("res=((v<<1)|(v>>7))&255", "c=v>>7"),
        1: ("res=((v>>1)|(v<<7))&255", "c=v&1"),
        2: ("res=((v<<1)|(cpu.f&1))&255", "c=v>>7"),
        3: ("res=(v>>1)|((cpu.f&1)<<7)", "c=v&1"),
        4: ("res=(v<<1)&255", "c=v>>7"),
        5: ("res=(v>>1)|(v&128)", "c=v&1"),
        6: ("res=((v<<1)|1)&255", "c=v>>7"),
        7: ("res=v>>1", "c=v&1"),
    }
    for op in range(256):
        x = op >> 6
        y = (op >> 3) & 7
        r = op & 7
        if r == 6:
            pre = "ad=(cpu.h<<8)|cpu.l\nv=mem[ad]"
            post = "mem[ad]=res"
            xb = "((ad>>8)&40)"
        else:
            pre = "v=cpu.%s" % REGN[r]
            post = "cpu.%s=res" % REGN[r]
            xb = "(v&40)"
        if x == 0:
            ops[op] = J(pre, rot[y][0], rot[y][1], "cpu.f=SZP35[res]|c", post,
                        "return %d" % (15 if r == 6 else 8))
        elif x == 1:
            ops[op] = J(pre, "z=v&%d" % (1 << y),
                        "cpu.f=(cpu.f&1)|16|%s|(0 if z else 68)|(z&128)" % xb,
                        "return %d" % (12 if r == 6 else 8))
        elif x == 2:
            ops[op] = J(pre, "res=v&%d" % (255 ^ (1 << y)), post,
                        "return %d" % (15 if r == 6 else 8))
        else:
            ops[op] = J(pre, "res=v|%d" % (1 << y), post,
                        "return %d" % (15 if r == 6 else 8))
    return ops


def blk_ld(inc, rep):
    L = ["hl=(cpu.h<<8)|cpu.l", "de=(cpu.d<<8)|cpu.e", "bc=(cpu.b<<8)|cpu.c",
         "v=mem[hl]", "mem[de]=v",
         "hl=(hl%+d)&65535" % inc, "de=(de%+d)&65535" % inc, "bc=(bc-1)&65535",
         "cpu.h=hl>>8\ncpu.l=hl&255", "cpu.d=de>>8\ncpu.e=de&255",
         "cpu.b=bc>>8\ncpu.c=bc&255",
         "n=v+cpu.a",
         "cpu.f=(cpu.f&193)|(n&8)|((n&2)<<4)|(4 if bc else 0)"]
    if rep:
        L.append("if bc:\n    cpu.pc=(cpu.pc-2)&65535\n    return 21")
    L.append("return 16")
    return J(*L)


def blk_cp(inc, rep):
    L = ["hl=(cpu.h<<8)|cpu.l", "bc=(cpu.b<<8)|cpu.c",
         "v=mem[hl]", "a=cpu.a", "r=(a-v)&255", "hf=(a^v^r)&16",
         "hl=(hl%+d)&65535" % inc, "bc=(bc-1)&65535",
         "cpu.h=hl>>8\ncpu.l=hl&255", "cpu.b=bc>>8\ncpu.c=bc&255",
         "n=r-(1 if hf else 0)",
         "cpu.f=(cpu.f&1)|(r&128)|(0 if r else 64)|hf|2|(4 if bc else 0)"
         "|(n&8)|((n&2)<<4)"]
    if rep:
        L.append("if bc and r:\n    cpu.pc=(cpu.pc-2)&65535\n    return 21")
    L.append("return 16")
    return J(*L)


def blk_io(is_in, inc, rep):
    L = ["hl=(cpu.h<<8)|cpu.l", "b=(cpu.b-1)&255"]
    L.append("tt=21 if b else 16" if rep else "tt=16")
    if is_in:
        L += ["f=cpu.port_in",
              "v=(f((cpu.b<<8)|cpu.c,cpu.t+tt)&255) if f else 255",
              "mem[hl]=v",
              "hl=(hl%+d)&65535" % inc,
              "k=v+((cpu.c%+d)&255)" % inc]
    else:
        L += ["v=mem[hl]",
              "hl=(hl%+d)&65535" % inc,
              "f=cpu.port_out",
              "if f:\n    f((b<<8)|cpu.c,v,cpu.t+tt)",
              "k=v+(hl&255)"]
    L += ["cpu.h=hl>>8\ncpu.l=hl&255", "cpu.b=b",
          "cpu.f=SZ35[b]|((v>>6)&2)|(17 if k>255 else 0)|(SZP35[(k&7)^b]&4)"]
    if rep:
        L.append("if b:\n    cpu.pc=(cpu.pc-2)&65535\n    return 21")
    L.append("return 16")
    return J(*L)


def ed_ops():
    ops = {}
    for r in range(8):
        # IN r,(C) / OUT (C),r
        setr = "" if r == 6 else "cpu.%s=v" % REGN[r]
        ops[0x40 + 8 * r] = J(
            "f=cpu.port_in",
            "v=(f((cpu.b<<8)|cpu.c,cpu.t+12)&255) if f else 255",
            "cpu.f=(cpu.f&1)|SZP35[v]", setr, "return 12")
        val = "0" if r == 6 else "cpu.%s" % REGN[r]
        ops[0x41 + 8 * r] = J(
            "f=cpu.port_out",
            "if f:\n    f((cpu.b<<8)|cpu.c,%s,cpu.t+12)" % val, "return 12")
    for p in range(4):
        v = pget(p, None)
        ops[0x42 + 16 * p] = J(  # SBC HL,rr
            "hl=(cpu.h<<8)|cpu.l", "v=" + v,
            "r=hl-v-(cpu.f&1)", "z=r&65535",
            "cpu.f=((z>>8)&168)|(0 if z else 64)|2|(((hl^v^z)>>8)&16)"
            "|(((hl^v)&(hl^z)&32768)>>13)|((r>>16)&1)",
            "cpu.h=z>>8\ncpu.l=z&255", "return 15")
        ops[0x4A + 16 * p] = J(  # ADC HL,rr
            "hl=(cpu.h<<8)|cpu.l", "v=" + v,
            "r=hl+v+(cpu.f&1)", "z=r&65535",
            "cpu.f=((z>>8)&168)|(0 if z else 64)|(((hl^v^z)>>8)&16)"
            "|(((hl^z)&(v^z)&32768)>>13)|(r>>16)",
            "cpu.h=z>>8\ncpu.l=z&255", "return 15")
        ops[0x43 + 16 * p] = J(F16, "w=" + v, "mem[v]=w&255",
                               "mem[(v+1)&65535]=w>>8", "return 20")
        ops[0x4B + 16 * p] = J(F16, "w=mem[v]|(mem[(v+1)&65535]<<8)",
                               pset(p, "w", None), "return 20")
    neg = ("a=cpu.a\nz=(-a)&255\n"
           "cpu.f=SZ35[z]|2|((a^z)&16)|(4 if a==128 else 0)|(1 if a else 0)\n"
           "cpu.a=z\nreturn 8")
    retn = ("cpu.iff1=cpu.iff2\nsp=cpu.sp\ncpu.pc=mem[sp]|(mem[(sp+1)&65535]<<8)\n"
            "cpu.sp=(sp+2)&65535\nreturn 14")
    for base in range(0x44, 0x7D + 1, 8):
        ops[base] = neg
        ops[base + 1] = retn
    ims = {0x46: 0, 0x4E: 0, 0x66: 0, 0x6E: 0, 0x56: 1, 0x76: 1, 0x5E: 2, 0x7E: 2}
    for op, m in ims.items():
        ops[op] = "cpu.im=%d\nreturn 8" % m
    ops[0x47] = "cpu.i=cpu.a\nreturn 9"
    ops[0x4F] = "cpu.r=cpu.a\nreturn 9"
    ops[0x57] = ("v=cpu.i\ncpu.a=v\n"
                 "cpu.f=(cpu.f&1)|SZ35[v]|(4 if cpu.iff2 else 0)\nreturn 9")
    ops[0x5F] = ("v=cpu.r\ncpu.a=v\n"
                 "cpu.f=(cpu.f&1)|SZ35[v]|(4 if cpu.iff2 else 0)\nreturn 9")
    ops[0x67] = J("ad=(cpu.h<<8)|cpu.l", "v=mem[ad]", "a=cpu.a",
                  "mem[ad]=((a<<4)|(v>>4))&255", "a=(a&240)|(v&15)", "cpu.a=a",
                  "cpu.f=(cpu.f&1)|SZP35[a]", "return 18")  # RRD
    ops[0x6F] = J("ad=(cpu.h<<8)|cpu.l", "v=mem[ad]", "a=cpu.a",
                  "mem[ad]=((v<<4)|(a&15))&255", "a=(a&240)|(v>>4)", "cpu.a=a",
                  "cpu.f=(cpu.f&1)|SZP35[a]", "return 18")  # RLD
    for off, inc in ((0x00, 1), (0x08, -1)):
        for rep in (0, 0x10):
            ops[0xA0 + off + rep] = blk_ld(inc, bool(rep))
            ops[0xA1 + off + rep] = blk_cp(inc, bool(rep))
            ops[0xA2 + off + rep] = blk_io(True, inc, bool(rep))
            ops[0xA3 + off + rep] = blk_io(False, inc, bool(rep))
    return ops


def ddcb_body(X):
    return J(
        "pc=cpu.pc", "d=mem[pc]", "op=mem[(pc+1)&65535]", "cpu.pc=(pc+2)&65535",
        "cpu.rc+=1",
        "ad=(cpu.%s+(d^128)-128)&65535" % X,
        "v=mem[ad]", "x=op>>6", "y=(op>>3)&7",
        "if x==1:\n    z=v&(1<<y)\n"
        "    cpu.f=(cpu.f&1)|16|((ad>>8)&40)|(0 if z else 68)|(z&128)\n    return 20",
        "if x==0:\n    res,cpu.f=_rot(y,v,cpu.f&1)",
        "elif x==2:\n    res=v&(255^(1<<y))",
        "else:\n    res=v|(1<<y)",
        "mem[ad]=res",
        "r=op&7",
        "if r!=6:\n    setattr(cpu,REGN[r],res)",
        "return 23")


def gen_source():
    lines = ["def _build(cpu, mem, main, cb, ed, dd, fd):"]

    def fn(name, body):
        lines.append("    def %s():" % name)
        for ln in body.split("\n"):
            lines.append("        " + ln)

    # unprefixed
    for op, body in main_ops(None).items():
        fn("m_%02X" % op, body)
        lines.append("    main[%d]=m_%02X" % (op, op))
    # CB
    for op, body in cb_ops().items():
        fn("c_%02X" % op, body)
        lines.append("    cb[%d]=c_%02X" % (op, op))
    # ED
    for op, body in ed_ops().items():
        fn("e_%02X" % op, body)
        lines.append("    ed[%d]=e_%02X" % (op, op))
    # DD / FD
    for X, tab, tag in (("ix", "dd", "d"), ("iy", "fd", "f")):
        for op, body in main_ops(X).items():
            fn("%s_%02X" % (tag, op), body)
            lines.append("    %s[%d]=%s_%02X" % (tab, op, tag, op))
        fn("%s_CB" % tag, ddcb_body(X))
        lines.append("    %s[203]=%s_CB" % (tab, tag))
        fn("%s_pfx" % tag, "\n".join([
            "pc=cpu.pc", "op=mem[pc]", "cpu.pc=(pc+1)&65535", "cpu.rc+=1",
            "h=%s[op]" % tab,
            "if h is None:\n    cpu.t+=4\n    return 4+main[op]()",
            "return h()"]))
        lines.append("    main[%d]=%s_pfx" % (0xDD if X == "ix" else 0xFD, tag))
    # CB / ED prefixes
    fn("m_CB", "pc=cpu.pc\nop=mem[pc]\ncpu.pc=(pc+1)&65535\ncpu.rc+=1\nreturn cb[op]()")
    lines.append("    main[203]=m_CB")
    fn("m_ED", "pc=cpu.pc\nop=mem[pc]\ncpu.pc=(pc+1)&65535\ncpu.rc+=1\n"
               "h=ed[op]\nif h is None:\n    return 8\nreturn h()")
    lines.append("    main[237]=m_ED")
    return "\n".join(lines) + "\n"


_NS = {"SZ35": SZ35, "SZP35": SZP35, "INC": INC, "DEC": DEC,
       "_rot": _rot, "REGN": REGN}
exec(compile(gen_source(), "<z80-generated>", "exec"), _NS)
_build = _NS["_build"]


# --------------------------------------------------------------------------
# CPU
# --------------------------------------------------------------------------


class Z80:
    __slots__ = ("mem", "port_in", "port_out", "main",
                 "a", "f", "b", "c", "d", "e", "h", "l",
                 "a_", "f_", "b_", "c_", "d_", "e_", "h_", "l_",
                 "ix", "iy", "sp", "pc", "i", "rc", "_r7",
                 "iff1", "iff2", "im", "halted", "t",
                 "_cb", "_ed", "_dd", "_fd", "machine", "frame_offset")

    MACHINE = None      # the machine model name (see contention.py); None = plain Z80

    def __new__(cls, memory=None, port_in=None, port_out=None, machine=None):
        if machine is not None and cls is Z80:
            import sys
            try:
                from contention import machine_class
            except ImportError:
                from .contention import machine_class
            cls = machine_class(sys.modules[__name__], machine)
        return object.__new__(cls)

    def __init__(self, memory=None, port_in=None, port_out=None, machine=None):
        if memory is None:
            memory = bytearray(65536)
        if not isinstance(memory, bytearray) or len(memory) != 65536:
            raise ValueError("memory must be a 65536-byte bytearray")
        self.mem = memory
        self.port_in = port_in
        self.port_out = port_out
        self.a = self.f = 0xFF
        self.b = self.c = self.d = self.e = self.h = self.l = 0
        self.a_ = self.f_ = 0xFF
        self.b_ = self.c_ = self.d_ = self.e_ = self.h_ = self.l_ = 0
        self.ix = self.iy = 0xFFFF
        self.sp = 0xFFFF
        self.pc = 0
        self.i = 0
        self.rc = 0
        self._r7 = 0
        self.iff1 = self.iff2 = False
        self.im = 0
        self.halted = False
        self.t = 0
        self.main = main = [None] * 256
        self._cb = cb = [None] * 256
        self._ed = ed = [None] * 256
        self._dd = dd = [None] * 256
        self._fd = fd = [None] * 256
        self.machine = self.MACHINE
        self.frame_offset = 0
        self._setup(memory, main, cb, ed, dd, fd)

    def _setup(self, memory, main, cb, ed, dd, fd):
        _build(self, memory, main, cb, ed, dd, fd)

    # --- R register (derived from the M1 counter) ---
    @property
    def r(self):
        return (self._r7 & 0x80) | (self.rc & 0x7F)

    @r.setter
    def r(self, v):
        self._r7 = v & 0x80
        self.rc = v & 0x7F

    # --- register pairs (convenience, not used by the hot path) ---
    @property
    def bc(self):
        return (self.b << 8) | self.c

    @bc.setter
    def bc(self, v):
        self.b = (v >> 8) & 255
        self.c = v & 255

    @property
    def de(self):
        return (self.d << 8) | self.e

    @de.setter
    def de(self, v):
        self.d = (v >> 8) & 255
        self.e = v & 255

    @property
    def hl(self):
        return (self.h << 8) | self.l

    @hl.setter
    def hl(self, v):
        self.h = (v >> 8) & 255
        self.l = v & 255

    @property
    def af(self):
        return (self.a << 8) | self.f

    @af.setter
    def af(self, v):
        self.a = (v >> 8) & 255
        self.f = v & 255

    # --- execution ---
    def step(self):
        pc = self.pc
        op = self.mem[pc]
        self.pc = (pc + 1) & 65535
        self.rc += 1
        t = self.t
        self.t = t + self.main[op]()

    def run(self, stop_pcs, t_limit):
        """Run until pc is in stop_pcs (checked before each instruction; returns
        that pc) or self.t >= t_limit (returns None)."""
        mem = self.mem
        main = self.main
        t = self.t
        while True:
            pc = self.pc
            if pc in stop_pcs:
                return pc
            if t >= t_limit:
                return None
            self.pc = (pc + 1) & 65535
            self.rc += 1
            t += main[mem[pc]]()
            self.t = t
