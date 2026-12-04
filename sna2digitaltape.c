/*
 * sna2digitaltape: a tape from a snapshot (.sna or .z80) of a 48K, 128K, +2, +2A, +3 or Pentagon 128:
 * a ROM-loaded BASIC program, then the snapshot in A1 blocks (a digital tape format, about 3.5 KB/s),
 * which starts the game where the snapshot left it. How the tape loads is in README.md.
 *
 *     cc -O2 -o sna2digitaltape sna2digitaltape.c -lz -lm -lpthread
 *     ./sna2digitaltape game.z80 -o game.tzx           # or .pzx, .wav
 *
 * It packs with its own ZX0 and writes the Z80 code itself, with the A1 loader and the ZX0 unpacker
 * from blobs.h (tools/gen_blobs.py). It is the C port of dig/sna2tape.py in
 * https://github.com/JSmith01/zx-p4-tape (branch experiment/sna2tape), and writes the same tapes.
 *
 * Copyright (c) 2026 Dmitry Zlygin. MIT licence (LICENSE).
 *
 * The ZX0 compressor below is Einar Saukas's (z88dk src/zx0, v2.2), made reentrant:
 *
 * (c) Copyright 2021 by Einar Saukas. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * The name of its author may not be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL <COPYRIGHT HOLDER> BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <zlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "blobs.h"

#define RUN_AT 0x7000           /* where the REM line's code runs: below $8000, which CLEAR 32767 keeps free */
#define DRES0 16                /* bytes at X's start for the low block's packed tail (ZX0's in-place delta) */
#define XSTACK 24               /* X's stack: dig.load and dzx0 */
#define DW 16                   /* bytes at R's start for W's packed tail */
#define B2STACK 12
#define GAP_MS 100              /* pause between A1 blocks */
#define BANK 16384
#define SCREEN 0x4000
#define ATTRS 0x5800
#define TOP 0x10000
#define CLOCK 3500000

typedef uint8_t u8;

static const char *g_input = "sna2digitaltape";

static void die(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "%s: ", g_input);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static void *xcalloc(size_t n, size_t k)
{
    void *p = calloc(n ? n : 1, k ? k : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

/* ------------------------------------------------------------------ bytes */

typedef struct {
    u8 *d;
    int n, cap;
} Buf;

static void put(Buf *b, int v)
{
    if (b->n == b->cap) {
        b->cap = b->cap ? 2 * b->cap : 256;
        b->d = realloc(b->d, b->cap);
        if (!b->d) {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    b->d[b->n++] = (u8)v;
}

static void put2(Buf *b, int v)
{
    put(b, v & 255);
    put(b, v >> 8 & 255);
}

static void putn(Buf *b, const u8 *s, int n)
{
    for (int i = 0; i < n; i++)
        put(b, s[i]);
}

static void put_le(Buf *b, uint32_t v, int n)
{
    for (int i = 0; i < n; i++)
        put(b, v >> 8 * i & 255);
}

static Buf bdup(const u8 *s, int n)
{
    Buf b = {0};
    putn(&b, s, n);
    return b;
}

/* ------------------------------------------------------------------ ZX0 (Einar Saukas), reentrant */

#define INITIAL_OFFSET 1
#define QTY_BLOCKS 10000
#define MAX_OFFSET_ZX0 32640
#define MAX_OFFSET_ZX7 2176

typedef struct zblock {
    struct zblock *chain, *ghost_chain;
    int bits, index, offset, references;
} ZBlock;

typedef struct {
    ZBlock *ghost_root, *dead_array;
    int dead_array_size;
    ZBlock **arrays;
    int narrays;
    /* compress() */
    u8 *output_data;
    int output_index, input_index, bit_index, bit_mask, diff, backtrack;
} ZCtx;

static ZBlock *z_allocate(ZCtx *z, int bits, int index, int offset, ZBlock *chain)
{
    ZBlock *ptr;
    if (z->ghost_root) {
        ptr = z->ghost_root;
        z->ghost_root = ptr->ghost_chain;
        if (ptr->chain && !--ptr->chain->references) {
            ptr->chain->ghost_chain = z->ghost_root;
            z->ghost_root = ptr->chain;
        }
    } else {
        if (!z->dead_array_size) {
            z->dead_array = xmalloc(QTY_BLOCKS * sizeof(ZBlock));
            z->arrays = realloc(z->arrays, (z->narrays + 1) * sizeof(ZBlock *));
            z->arrays[z->narrays++] = z->dead_array;
            z->dead_array_size = QTY_BLOCKS;
        }
        ptr = &z->dead_array[--z->dead_array_size];
    }
    ptr->bits = bits;
    ptr->index = index;
    ptr->offset = offset;
    if (chain)
        chain->references++;
    ptr->chain = chain;
    ptr->references = 0;
    return ptr;
}

static void z_assign(ZCtx *z, ZBlock **ptr, ZBlock *chain)
{
    chain->references++;
    if (*ptr && !--(*ptr)->references) {
        (*ptr)->ghost_chain = z->ghost_root;
        z->ghost_root = *ptr;
    }
    *ptr = chain;
}

static int offset_ceiling(int index, int offset_limit)
{
    return index > offset_limit ? offset_limit : index < INITIAL_OFFSET ? INITIAL_OFFSET : index;
}

static int elias_gamma_bits(int value)
{
    int bits = 1;
    while (value >>= 1)
        bits += 2;
    return bits;
}

static ZBlock *z_optimize(ZCtx *z, const u8 *input_data, int input_size, int skip, int offset_limit)
{
    int bits, index, offset, length, bits2, best_length_size;
    int max_offset = offset_ceiling(input_size - 1, offset_limit);
    ZBlock **last_literal = xcalloc(max_offset + 1, sizeof(ZBlock *));
    ZBlock **last_match = xcalloc(max_offset + 1, sizeof(ZBlock *));
    ZBlock **optimal = xcalloc(input_size, sizeof(ZBlock *));
    int *match_length = xcalloc(max_offset + 1, sizeof(int));
    int *best_length = xcalloc(input_size > 2 ? input_size : 3, sizeof(int));
    if (input_size > 2)
        best_length[2] = 2;
    z_assign(z, &last_match[INITIAL_OFFSET], z_allocate(z, -1, skip - 1, INITIAL_OFFSET, NULL));
    for (index = skip; index < input_size; index++) {
        best_length_size = 2;
        max_offset = offset_ceiling(index, offset_limit);
        for (offset = 1; offset <= max_offset; offset++) {
            if (index != skip && index >= offset && input_data[index] == input_data[index - offset]) {
                if (last_literal[offset]) {
                    length = index - last_literal[offset]->index;
                    bits = last_literal[offset]->bits + 1 + elias_gamma_bits(length);
                    z_assign(z, &last_match[offset], z_allocate(z, bits, index, offset, last_literal[offset]));
                    if (!optimal[index] || optimal[index]->bits > bits)
                        z_assign(z, &optimal[index], last_match[offset]);
                }
                if (++match_length[offset] > 1) {
                    if (best_length_size < match_length[offset]) {
                        bits = optimal[index - best_length[best_length_size]]->bits
                               + elias_gamma_bits(best_length[best_length_size] - 1);
                        do {
                            best_length_size++;
                            bits2 = optimal[index - best_length_size]->bits + elias_gamma_bits(best_length_size - 1);
                            if (bits2 <= bits) {
                                best_length[best_length_size] = best_length_size;
                                bits = bits2;
                            } else {
                                best_length[best_length_size] = best_length[best_length_size - 1];
                            }
                        } while (best_length_size < match_length[offset]);
                    }
                    length = best_length[match_length[offset]];
                    bits = optimal[index - length]->bits + 8 + elias_gamma_bits((offset - 1) / 128 + 1)
                           + elias_gamma_bits(length - 1);
                    if (!last_match[offset] || last_match[offset]->index != index || last_match[offset]->bits > bits) {
                        z_assign(z, &last_match[offset], z_allocate(z, bits, index, offset, optimal[index - length]));
                        if (!optimal[index] || optimal[index]->bits > bits)
                            z_assign(z, &optimal[index], last_match[offset]);
                    }
                }
            } else {
                match_length[offset] = 0;
                if (last_match[offset]) {
                    length = index - last_match[offset]->index;
                    bits = last_match[offset]->bits + 1 + elias_gamma_bits(length) + length * 8;
                    z_assign(z, &last_literal[offset], z_allocate(z, bits, index, 0, last_match[offset]));
                    if (!optimal[index] || optimal[index]->bits > bits)
                        z_assign(z, &optimal[index], last_literal[offset]);
                }
            }
        }
    }
    ZBlock *r = optimal[input_size - 1];
    free(last_literal);
    free(last_match);
    free(optimal);
    free(match_length);
    free(best_length);
    return r;
}

static void z_read_bytes(ZCtx *z, int n, int *delta)
{
    z->input_index += n;
    z->diff += n;
    if (*delta < z->diff)
        *delta = z->diff;
}

static void z_write_byte(ZCtx *z, int value)
{
    z->output_data[z->output_index++] = (u8)value;
    z->diff--;
}

static void z_write_bit(ZCtx *z, int value)
{
    if (z->backtrack) {
        if (value)
            z->output_data[z->output_index - 1] |= 1;
        z->backtrack = 0;
    } else {
        if (!z->bit_mask) {
            z->bit_mask = 128;
            z->bit_index = z->output_index;
            z_write_byte(z, 0);
        }
        if (value)
            z->output_data[z->bit_index] |= z->bit_mask;
        z->bit_mask >>= 1;
    }
}

static void z_write_gamma(ZCtx *z, int value, int invert_mode)
{
    int i;
    for (i = 2; i <= value; i <<= 1)
        ;
    i >>= 1;
    while (i >>= 1) {
        z_write_bit(z, 0);
        z_write_bit(z, invert_mode ? !(value & i) : (value & i));
    }
    z_write_bit(z, 1);
}

/* forward, not backwards; the v2 format (invert mode) */
static u8 *z_compress(ZCtx *z, ZBlock *optimal, const u8 *input_data, int input_size, int *output_size, int *delta)
{
    ZBlock *prev, *next;
    int last_offset = INITIAL_OFFSET, length, i;
    *output_size = (optimal->bits + 25) / 8;
    z->output_data = xcalloc(*output_size, 1);
    prev = NULL;
    while (optimal) {
        next = optimal->chain;
        optimal->chain = prev;
        prev = optimal;
        optimal = next;
    }
    z->diff = *output_size - input_size;
    *delta = 0;
    z->input_index = 0;
    z->output_index = 0;
    z->bit_mask = 0;
    z->backtrack = 1;
    for (optimal = prev->chain; optimal; prev = optimal, optimal = optimal->chain) {
        length = optimal->index - prev->index;
        if (!optimal->offset) {
            z_write_bit(z, 0);
            z_write_gamma(z, length, 0);
            for (i = 0; i < length; i++) {
                z_write_byte(z, input_data[z->input_index]);
                z_read_bytes(z, 1, delta);
            }
        } else if (optimal->offset == last_offset) {
            z_write_bit(z, 0);
            z_write_gamma(z, length, 0);
            z_read_bytes(z, length, delta);
        } else {
            z_write_bit(z, 1);
            z_write_gamma(z, (optimal->offset - 1) / 128 + 1, 1);
            z_write_byte(z, (127 - (optimal->offset - 1) % 128) << 1);
            z->backtrack = 1;
            z_write_gamma(z, length - 1, 0);
            z_read_bytes(z, length, delta);
            last_offset = optimal->offset;
        }
    }
    z_write_bit(z, 1);
    z_write_gamma(z, 256, 1);
    return z->output_data;
}

typedef struct zentry {
    struct zentry *next;
    u8 *in;
    int n, quick;
    Buf out;
    int delta;
} ZEntry;

static ZEntry *zcache;
static pthread_mutex_t zlock = PTHREAD_MUTEX_INITIALIZER;

static ZEntry *zfind(const u8 *data, int n, int quick)
{
    for (ZEntry *e = zcache; e; e = e->next)
        if (e->n == n && e->quick == quick && !memcmp(e->in, data, n))
            return e;
    return NULL;
}

/* (packed bytes, delta): forward, for dzx0_standard. The result stays valid: it is cached. */
static const ZEntry *zx0(const u8 *data, int n, int quick)
{
    pthread_mutex_lock(&zlock);
    ZEntry *e = zfind(data, n, quick);
    pthread_mutex_unlock(&zlock);
    if (e)
        return e;
    if (n <= 0)
        die("ZX0: nothing to pack");
    ZCtx z = {0};
    int size, delta;
    u8 *out = z_compress(&z, z_optimize(&z, data, n, 0, quick ? MAX_OFFSET_ZX7 : MAX_OFFSET_ZX0), data, n, &size, &delta);
    for (int i = 0; i < z.narrays; i++)
        free(z.arrays[i]);
    free(z.arrays);
    pthread_mutex_lock(&zlock);
    e = zfind(data, n, quick);
    if (!e) {
        e = xcalloc(1, sizeof *e);
        e->in = xmalloc(n);
        memcpy(e->in, data, n);
        e->n = n;
        e->quick = quick;
        e->out.d = out;
        e->out.n = e->out.cap = size;
        e->delta = delta;
        e->next = zcache;
        zcache = e;
    } else {
        free(out);
    }
    pthread_mutex_unlock(&zlock);
    return e;
}

typedef struct {
    const u8 *data;
    int n, quick;
    const ZEntry *r;
} ZJob;

static void *zjob_run(void *a)
{
    ZJob *j = a;
    j->r = zx0(j->data, j->n, j->quick);
    return NULL;
}

/* the jobs, in parallel */
static void zx0_many(ZJob *jobs, int n)
{
    pthread_t t[16];
    for (int i = 0; i < n; i++)
        if (pthread_create(&t[i], NULL, zjob_run, &jobs[i]))
            zjob_run(&jobs[i]), t[i] = 0;
    for (int i = 0; i < n; i++)
        if (t[i])
            pthread_join(t[i], NULL);
}

static int deflate_len(const u8 *data, int n)
{
    uLongf len = compressBound(n);
    u8 *out = xmalloc(len);
    if (compress2(out, &len, data, n, 9) != Z_OK)
        die("zlib failed");
    free(out);
    return (int)len;
}

/* ------------------------------------------------------------------ snapshots */

typedef struct {
    u8 ram[49152];              /* the 48K the Z80 sees, $4000-$FFFF */
    int m128;                   /* banks, p7ffd, p1ffd: a 128K's state */
    u8 banks[8][BANK];
    int p7ffd, p1ffd;           /* p1ffd -1: none */
    int has_ay, ay_sel;
    int pentagon;               /* the snapshot says it is a Pentagon 128's */
    u8 ay[16];
    int a, f, b, c, d, e, h, l, a_, f_, b_, c_, d_, e_, h_, l_;
    int ix, iy, sp, pc, i, r, iff1, iff2, im, border;
} Snap;

static int w16(const u8 *d, int i)
{
    return d[i] | d[i + 1] << 8;
}

static void set128(Snap *s, int p7ffd)
{
    s->m128 = 1;
    s->p7ffd = p7ffd;
    memcpy(s->ram, s->banks[5], BANK);
    memcpy(s->ram + BANK, s->banks[2], BANK);
    memcpy(s->ram + 2 * BANK, s->banks[p7ffd & 7], BANK);
}

static Snap *parse_sna(const u8 *d, long len)
{
    if (len != 49179 && len != 131103 && len != 147487)
        die("not a .sna: %ld bytes", len);
    Snap *s = xcalloc(1, sizeof *s);
    s->p1ffd = -1;
    s->i = d[0];
    s->l_ = d[1], s->h_ = d[2], s->e_ = d[3], s->d_ = d[4], s->c_ = d[5], s->b_ = d[6], s->f_ = d[7], s->a_ = d[8];
    s->l = d[9], s->h = d[10], s->e = d[11], s->d = d[12], s->c = d[13], s->b = d[14];
    s->iy = w16(d, 15), s->ix = w16(d, 17), s->iff2 = d[19] >> 2 & 1, s->r = d[20], s->f = d[21], s->a = d[22];
    s->sp = w16(d, 23), s->im = d[25] & 3, s->border = d[26] & 7;
    s->iff1 = s->iff2;
    if (len == 49179) {
        memcpy(s->ram, d + 27, 49152);
        if (s->sp < 0x4000 || s->sp > 0xfffe)
            die(".sna with SP %04x: no PC on the stack", s->sp);
        s->pc = w16(s->ram, s->sp - 0x4000);
        s->sp = (s->sp + 2) & 0xffff;
        return s;
    }
    /* 128K: banks 5, 2 and the one paged, PC, $7FFD, TR-DOS, then the others from bank 0 up */
    s->pc = w16(d, 49179);
    if (d[49182] & 1)
        die("a .sna taken with the TR-DOS ROM paged in, which a tape can't page");
    int p7ffd = d[49181], have[8] = {0};
    memcpy(s->banks[5], d + 27, BANK);
    memcpy(s->banks[2], d + 16411, BANK);
    have[5] = have[2] = 1;
    if (!have[p7ffd & 7]) {
        memcpy(s->banks[p7ffd & 7], d + 32795, BANK);
        have[p7ffd & 7] = 1;
    }
    long i = 49183;
    static const int rest[] = {0, 1, 3, 4, 6, 7};
    for (int k = 0; k < 6; k++) {
        int b = rest[k];
        if (have[b])
            continue;
        if (i + BANK > len)
            die("a bank is short");
        memcpy(s->banks[b], d + i, BANK);
        i += BANK;
    }
    set128(s, p7ffd);
    return s;
}

/* .z80's RLE: ED ED n v is n of v. 0 if the result is short. */
static int unrle(const u8 *src, long len, u8 *out, int n)
{
    int k = 0;
    long i = 0;
    while (i < len && k < n) {
        if (src[i] == 0xed && i + 1 < len && src[i + 1] == 0xed) {
            if (i + 3 >= len)
                die("a .z80's packed bytes end too soon");
            for (int c = 0; c < src[i + 2] && k < n; c++)
                out[k++] = src[i + 3];
            i += 4;
        } else {
            out[k++] = src[i++];
        }
    }
    return k == n;
}

static Snap *parse_z80(const u8 *d, long len)
{
    if (len < 30)
        die("not a .z80: %ld bytes", len);
    Snap *s = xcalloc(1, sizeof *s);
    s->p1ffd = -1;
    int f12 = d[12] != 255 ? d[12] : 1;
    s->a = d[0], s->f = d[1], s->c = d[2], s->b = d[3], s->l = d[4], s->h = d[5], s->sp = w16(d, 8), s->i = d[10];
    s->r = (d[11] & 0x7f) | (f12 & 1) << 7, s->border = f12 >> 1 & 7, s->e = d[13], s->d = d[14];
    s->c_ = d[15], s->b_ = d[16], s->e_ = d[17], s->d_ = d[18], s->l_ = d[19], s->h_ = d[20];
    s->a_ = d[21], s->f_ = d[22], s->iy = w16(d, 23), s->ix = w16(d, 25);
    s->iff1 = d[27] & 1, s->iff2 = d[28] & 1, s->im = d[29] & 3;
    int pc = w16(d, 6);
    if (pc) {                                   /* version 1: 48K */
        const u8 *body = d + 30;
        long n = len - 30;
        s->pc = pc;
        if (f12 & 0x20) {
            if (n >= 4 && !memcmp(body + n - 4, "\x00\xed\xed\x00", 4))
                n -= 4;
            if (!unrle(body, n, s->ram, 49152))
                die("a short version 1 .z80");
        } else {
            if (n < 49152)
                die("a short version 1 .z80");
            memcpy(s->ram, body, 49152);
        }
        return s;
    }
    if (len < 34)
        die("a short .z80");
    int xlen = w16(d, 30);
    if (len < 32 + xlen || xlen < 23)
        die("a short .z80");
    s->pc = w16(d, 32);
    int hw = d[34], v3 = xlen != 23;
    int plus3 = v3 && (hw == 7 || hw == 8 || hw == 13);
    s->pentagon = hw == 9;                      /* in versions 2 and 3; 10, Scorpion 256, pages otherwise */
    int is128 = (!v3 ? (hw == 3 || hw == 4) : (hw == 4 || hw == 5 || hw == 6 || hw == 7 || hw == 8 || hw == 12 || hw == 13))
                || s->pentagon;
    int is48 = hw == 0 || hw == 1 || (v3 && hw == 3);
    if (!is48 && !is128)
        die("a .z80 for hardware %d, not a 48K, 128K, +2, +2A, +3 or Pentagon 128", hw);
    if (is128 || d[37] & 4) {
        s->has_ay = 1;
        memcpy(s->ay, d + 39, 16);
        s->ay_sel = d[38] & 15;
    }
    static u8 pages[12][BANK];
    int have[12] = {0};
    memset(pages, 0, sizeof pages);
    long i = 32 + xlen;
    while (i + 3 <= len) {
        int ln = w16(d, i), pg = d[i + 2];
        i += 3;
        int ok;
        u8 tmp[BANK];
        if (ln == 0xffff) {
            ok = i + BANK <= len;
            if (ok)
                memcpy(tmp, d + i, BANK);
            i += BANK;
        } else {
            if (i + ln > len)
                ln = (int)(len - i);
            ok = unrle(d + i, ln, tmp, BANK);
            i += ln;
        }
        if (pg < 12) {
            if (!ok)
                die("page %d of the .z80 is short", pg);
            memcpy(pages[pg], tmp, BANK);
            have[pg] = 1;
        }
    }
    if (is48) {
        memcpy(s->ram, pages[8], BANK);
        memcpy(s->ram + BANK, pages[4], BANK);
        memcpy(s->ram + 2 * BANK, pages[5], BANK);
        return s;
    }
    if (plus3 && xlen >= 55) {
        s->p1ffd = d[86];
        if (s->p1ffd & 1)
            die("a +3 snapshot in the +3's special paging mode");
    }
    for (int b = 0; b < 8; b++)
        memcpy(s->banks[b], pages[b + 3], BANK);
    set128(s, d[35]);
    return s;
}

static Snap *load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        die("can't read it");
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    u8 *d = xmalloc(len + 1);
    if (len < 0 || fread(d, 1, len, f) != (size_t)len)
        die("can't read it");
    fclose(f);
    size_t pl = strlen(path);
    int sna = pl >= 4 && !strcasecmp(path + pl - 4, ".sna");
    Snap *s = sna ? parse_sna(d, len) : parse_z80(d, len);
    free(d);
    return s;
}

/* The snapshot for a 48K tape or a 128K one. auto: 128K for a 128K snapshot, unless its paging is
   locked as a 48K's (bank 0, the normal screen, the 48K ROM). */
static void for_target(Snap *s, const char *target)
{
    if (!s->m128) {
        if (!strcmp(target, "128k"))
            die("a 48K snapshot: it makes a 48K tape, which loads on a 128K too");
        return;
    }
    if (!strcmp(target, "48k") || (!strcmp(target, "auto") && (s->p7ffd & 0x3f) == 0x30)) {
        s->m128 = 0;                            /* the 48K the Z80 sees; the AY stays */
        s->p1ffd = -1;
    }
}

/* ------------------------------------------------------------------ A1 blocks */

static void check_bytes(const u8 *data, int n, int *c1, int *c2)
{
    int s1 = 0, s2 = 0;
    for (int i = 0; i < n; i++) {
        s1 = (s1 + data[i]) & 255;
        s2 = (s2 + s1) & 255;
    }
    int A = -s1 & 255, B = -s2 & 255;
    *c1 = (B - (n + 1) * A) & 255;
    *c2 = (A - *c1) & 255;
}

#define A1_H 144
#define A1_D 72
#define PILOT 1024

static long block_t(const u8 *data, int n)
{
    long t = 0;
    for (int k = 0; k < PILOT / 2; k++)
        t += 2 * (720 + 3 * (k % 13));
    t += 360 + 480;
    int c1, c2;
    check_bytes(data, n, &c1, &c2);
    for (int i = -2; i < n; i++) {
        int b = i == -2 ? c1 : i == -1 ? c2 : data[i];
        t += 4 * A1_H + A1_D * ((b >> 6) + (b >> 4 & 3) + (b >> 2 & 3) + (b & 3));
    }
    return t + 2 * (A1_H + 4 * A1_D);
}

typedef struct {
    int *p;
    int n, cap;
} Pulses;

static void pp(Pulses *p, int v)
{
    if (p->n == p->cap) {
        p->cap = p->cap ? 2 * p->cap : 4096;
        p->p = realloc(p->p, p->cap * sizeof(int));
        if (!p->p) {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    p->p[p->n++] = v;
}

static Pulses dig_pulses(const u8 *data, int n)
{
    Pulses p = {0};
    if (n < 1 || n > 65533)
        die("an A1 block holds 1 to 65533 bytes");
    for (int k = 0; k < PILOT / 2; k++) {
        int q = 720 + 3 * (k % 13);
        pp(&p, q);
        pp(&p, q);
    }
    pp(&p, 360);
    pp(&p, 480);
    int c1, c2;
    check_bytes(data, n, &c1, &c2);
    for (int i = -2; i < n; i++) {
        int b = i == -2 ? c1 : i == -1 ? c2 : data[i];
        for (int sh = 6; sh >= 0; sh -= 2)
            pp(&p, A1_H + A1_D * (b >> sh & 3));
    }
    pp(&p, 2 * (A1_H + 4 * A1_D));
    return p;
}

/* ------------------------------------------------------------------ generated code */

enum { OP_LOAD, OP_UNPACK, OP_COPY, OP_PAGE, OP_PAGE1FFD, OP_AY };

typedef struct {
    int kind, a, b, n;          /* load a, n; unpack a -> b; copy a -> b, n; page a */
    u8 ay[16];
    int sel;
} Op;

typedef struct {
    Op *v;
    int n, cap;
} Ops;

static void op_add(Ops *o, int kind, int a, int b, int n)
{
    if (o->n == o->cap) {
        o->cap = o->cap ? 2 * o->cap : 32;
        o->v = realloc(o->v, o->cap * sizeof(Op));
    }
    Op *op = &o->v[o->n++];
    memset(op, 0, sizeof *op);
    op->kind = kind, op->a = a, op->b = b, op->n = n;
}

/* the blob at offset at of b, assembled for the address org */
static void reloc(Buf *b, int at, int org, const int *plus, int np, const int *minus, int nm)
{
    for (int k = 0; k < np; k++) {
        int i = at + plus[k], w = (b->d[i] | b->d[i + 1] << 8) + org;
        b->d[i] = w & 255, b->d[i + 1] = w >> 8 & 255;
    }
    for (int k = 0; k < nm; k++) {
        int i = at + minus[k], w = (b->d[i] | b->d[i + 1] << 8) - org;
        b->d[i] = w & 255, b->d[i + 1] = w >> 8 & 255;
    }
}

static int put_dzx0(Buf *b, int org_of_buf)
{
    int at = b->n;
    putn(b, DZX0, sizeof DZX0);
    reloc(b, at, org_of_buf + at, dzx0_plus, DZX0_PLUS_N, dzx0_minus, DZX0_MINUS_N);
    return org_of_buf + at;
}

/* The loader's driver, then dig.load and dzx0. */
static Buf x_code(int xcode, int x1, const Ops *ops, int b2)
{
    Buf s = {0};
    int fixfail[64], nfail = 0, fixload[64], nload = 0, fixz[64], nz = 0, any_unpack = 0;
    put(&s, 0xf3);                              /* di */
    put(&s, 0x31), put2(&s, x1 & 0xffff);      /* ld sp,x1 */
    for (int k = 0; k < ops->n; k++) {
        const Op *op = &ops->v[k];
        switch (op->kind) {
        case OP_LOAD:
            put(&s, 0xdd), put(&s, 0x21), put2(&s, op->a);         /* ld ix,a */
            put(&s, 0x11), put2(&s, op->n);                          /* ld de,n */
            put(&s, 0xcd), fixload[nload++] = s.n, put2(&s, 0);      /* call dig.load */
            put(&s, 0xd2), fixfail[nfail++] = s.n, put2(&s, 0);      /* jp nc,fail */
            break;
        case OP_UNPACK:
            any_unpack = 1;
            put(&s, 0x21), put2(&s, op->a);
            put(&s, 0x11), put2(&s, op->b);
            put(&s, 0xcd), fixz[nz++] = s.n, put2(&s, 0);           /* call dzx0_standard */
            break;
        case OP_COPY:
            put(&s, 0x21), put2(&s, op->a);
            put(&s, 0x11), put2(&s, op->b);
            put(&s, 0x01), put2(&s, op->n);
            put(&s, 0xed), put(&s, 0xb0);
            break;
        case OP_PAGE:
        case OP_PAGE1FFD:
            put(&s, 0x01), put2(&s, op->kind == OP_PAGE ? 0x7ffd : 0x1ffd);
            put(&s, 0x3e), put(&s, op->a);
            put(&s, 0xed), put(&s, 0x79);
            break;
        case OP_AY: {                           /* registers 0-15 from the table, then the selection */
            int table = xcode + s.n + 26;
            put(&s, 0x21), put2(&s, table);     /* ld hl,ayk */
            put(&s, 0xaf);                      /* xor a */
            put(&s, 0x01), put2(&s, 0xfffd);    /* ayk_next: ld bc,$fffd */
            put(&s, 0xed), put(&s, 0x79);       /* out (c),a */
            put(&s, 0x06), put(&s, 0xc0);       /* ld b,$c0 */
            put(&s, 0xed), put(&s, 0xa3);       /* outi */
            put(&s, 0x3c);                      /* inc a */
            put(&s, 0xfe), put(&s, 16);         /* cp 16 */
            put(&s, 0x38), put(&s, 0xf2);       /* jr c,ayk_next */
            put(&s, 0x06), put(&s, 0xff);       /* ld b,$ff */
            put(&s, 0x3e), put(&s, op->sel);    /* ld a,sel */
            put(&s, 0xed), put(&s, 0x79);       /* out (c),a */
            put(&s, 0x18), put(&s, 16);         /* jr ayk_end */
            if (xcode + s.n != table)
                die("internal: the AY table is misplaced");
            putn(&s, op->ay, 16);
            break;
        }
        }
        if (nload >= 60 || nz >= 60)
            die("internal: too many steps");
    }
    put(&s, 0xc3), put2(&s, b2);                /* jp b2 */
    int fail = xcode + s.n;
    put(&s, 0x3e), put(&s, 2);                  /* fail: ld a,2 */
    put(&s, 0xd3), put(&s, 0xfe);               /* out ($fe),a */
    put(&s, 0x76);                              /* halt: interrupts are off, it stops here */
    int dl = s.n;
    putn(&s, DIGLOAD, sizeof DIGLOAD);
    reloc(&s, dl, xcode + dl, digload_plus, DIGLOAD_PLUS_N, digload_minus, DIGLOAD_MINUS_N);
    int dz = any_unpack ? put_dzx0(&s, xcode) : 0;
    for (int k = 0; k < nfail; k++)
        s.d[fixfail[k]] = fail & 255, s.d[fixfail[k] + 1] = fail >> 8;
    for (int k = 0; k < nload; k++)
        s.d[fixload[k]] = (xcode + dl) & 255, s.d[fixload[k] + 1] = (xcode + dl) >> 8;
    for (int k = 0; k < nz; k++)
        s.d[fixz[k]] = dz & 255, s.d[fixz[k] + 1] = dz >> 8;
    return s;
}

/* The finishing code in R: X's bytes back, W's unpacked in place, the registers but DE, BC, HL and
   AF, then R's fill set up for T's LDIR. */
static Buf b2_code(int at, const Snap *g, int x0, int w0, int wz_at, int r0, int nr, int fill, int t0, int rv)
{
    static const u8 im[4] = {0x46, 0x56, 0x5e, 0x00};
    if (g->im > 2)
        die("the snapshot's interrupt mode is %d", g->im);
    Buf s = {0};
    int dz = at + 74, afp = at + 72, stack_top = at + 74 + (int)sizeof DZX0 + B2STACK;
    put(&s, 0x31), put2(&s, stack_top & 0xffff);
    put(&s, 0x21), put2(&s, w0), put(&s, 0x11), put2(&s, x0), put(&s, 0xcd), put2(&s, dz);
    put(&s, 0x21), put2(&s, wz_at), put(&s, 0x11), put2(&s, w0), put(&s, 0xcd), put2(&s, dz);
    put(&s, 0x3e), put(&s, g->i), put(&s, 0xed), put(&s, 0x47);            /* ld i,a */
    put(&s, 0xed), put(&s, im[g->im]);
    put(&s, 0x31), put2(&s, afp), put(&s, 0xf1), put(&s, 0x08);            /* pop af, ex af,af' */
    put(&s, 0x01), put2(&s, g->b_ << 8 | g->c_);
    put(&s, 0x11), put2(&s, g->d_ << 8 | g->e_);
    put(&s, 0x21), put2(&s, g->h_ << 8 | g->l_);
    put(&s, 0xd9);                                                          /* exx */
    put(&s, 0xdd), put(&s, 0x21), put2(&s, g->ix);
    put(&s, 0xfd), put(&s, 0x21), put2(&s, g->iy);
    put(&s, 0x3e), put(&s, g->border), put(&s, 0xd3), put(&s, 0xfe);
    put(&s, 0x21), put2(&s, r0), put(&s, 0x11), put2(&s, (r0 + 1) & 0xffff), put(&s, 0x01), put2(&s, nr - 1);
    put(&s, 0x36), put(&s, fill);
    put(&s, 0x3e), put(&s, rv & 255), put(&s, 0xed), put(&s, 0x4f);       /* ld r,a */
    put(&s, 0xc3), put2(&s, t0);
    if (s.n != 72)
        die("internal: B2's layout");
    put(&s, g->f_), put(&s, g->a_);
    put_dzx0(&s, at);
    for (int k = 0; k < B2STACK; k++)
        put(&s, 0);
    return s;
}

static int t_len(const Snap *s, int at_sp)
{
    return 2 + 3 + 4 + (at_sp ? 0 : 3) + s->iff1 + 3 + 8;
}

/* T: LDIR (R's fill), DE BC HL AF from its own tail, SP, EI if on, JP PC. Its tail ends at SP when
   T is just below it; elsewhere it sets SP after. m1: its M1 cycles after the LDIR. */
static Buf t_code(const Snap *g, int t0, int *m1)
{
    int sp = g->sp;
    int at_sp = ((t0 + t_len(g, 1)) & 0xffff) == sp;
    int n = t_len(g, at_sp), vals = n - 8;
    Buf c = {0};
    put(&c, 0xed), put(&c, 0xb0);
    put(&c, 0x31), put2(&c, (t0 + vals) & 0xffff);
    put(&c, 0xd1), put(&c, 0xc1), put(&c, 0xe1), put(&c, 0xf1);
    if (!at_sp)
        put(&c, 0x31), put2(&c, sp);
    if (g->iff1)
        put(&c, 0xfb);
    put(&c, 0xc3), put2(&c, g->pc);
    put(&c, g->e), put(&c, g->d), put(&c, g->c), put(&c, g->b), put(&c, g->l), put(&c, g->h), put(&c, g->f), put(&c, g->a);
    if (c.n != n)
        die("internal: T's length");
    *m1 = 1 + 4 + (at_sp ? 0 : 1) + g->iff1 + 1;
    return c;
}

static Buf stub_code(int xcode, const Buf *code, int packed, int m128)
{
    static const u8 p128[] = {
        0xf3, 0x01, 0xfd, 0x1f, 0x3e, 0x04, 0xed, 0x79,     /* di; $1FFD: the 48K ROM (bit 2) */
        0x06, 0x7f, 0x3e, 0x10, 0xed, 0x79,                 /* the 48K ROM, bank 0; not locked */
        0x21, 0x00, 0xc0, 0x77, 0x3c, 0xed, 0x79, 0x77,     /* a 128K: bank 1's $C000 is not bank 0's */
        0x3d, 0xed, 0x79, 0xbe, 0x28, 0x03,
        0xfb, 0xcf, 0x03};                                  /* a 48K: 4 Out of memory */
    static const u8 p48[] = {
        0xf3, 0x01, 0xfd, 0x1f, 0x3e, 0x04, 0xed, 0x79,
        0x06, 0x7f, 0x3e, 0x30, 0xed, 0x79};                /* bank 0, the 48K ROM; locked */
    Buf p = {0};                                            /* the payload, at RUN_AT */
    if (m128)
        putn(&p, p128, sizeof p128);
    else
        putn(&p, p48, sizeof p48);
    int fix = p.n + 1;
    put(&p, 0x21), put2(&p, 0);                             /* ld hl,packed */
    put(&p, 0x11), put2(&p, xcode);
    if (packed) {
        put(&p, 0xd5);                                      /* push de, then dzx0 returns to it */
        put_dzx0(&p, RUN_AT);
    } else {
        put(&p, 0x01), put2(&p, code->n);
        put(&p, 0xed), put(&p, 0xb0);
        put(&p, 0xc3), put2(&p, xcode);
    }
    int at = RUN_AT + p.n;
    p.d[fix] = at & 255, p.d[fix + 1] = at >> 8;
    putn(&p, code->d, code->n);
    if (RUN_AT + p.n > 0x7f00)
        die("the loader is too long for its place below $7F00");
    Buf s = {0};
    put(&s, 0x21), put2(&s, 15);                            /* ld hl,payload - stub */
    put(&s, 0x09);                                          /* add hl,bc: BC is the address USR called */
    put(&s, 0x11), put2(&s, RUN_AT);
    put(&s, 0x01), put2(&s, p.n);
    put(&s, 0xed), put(&s, 0xb0);
    put(&s, 0xc3), put2(&s, RUN_AT);
    putn(&s, p.d, p.n);
    free(p.d);
    return s;
}

/* ------------------------------------------------------------------ the screen */

static double weight(int row)
{
    return 1 + (row < 23 - row ? row : 23 - row) / 4.0;
}

static int popc(int v)
{
    return __builtin_popcount(v & 255);
}

/* Visible pixels changed when the byte at a becomes v, weighted by row. */
static double damage(const u8 *ram, int a, int v)
{
    int o = ram[a - SCREEN];
    if (o == v)
        return 0;
    if (a < ATTRS) {
        int off = a - SCREEN;
        int y = (off >> 5 & 0xc0) | (off >> 8 & 7) | (off >> 2 & 0x38), x = off & 31;
        int at = ram[ATTRS - SCREEN + (y >> 3) * 32 + x];
        if ((at & 7) == (at >> 3 & 7))
            return 0;
        return popc(o ^ v) * weight(y >> 3);
    }
    if (a >= 0x5b00)
        return 0;
    int row = (a - ATTRS) / 32, x = (a - ATTRS) % 32;
    int i0 = (o & 7) | (o >> 6 & 1) << 3, p0 = (o >> 3 & 7) | (o >> 6 & 1) << 3;
    int i1 = (v & 7) | (v >> 6 & 1) << 3, p1 = (v >> 3 & 7) | (v >> 6 & 1) << 3;
    int n = 0;
    for (int k = 0; k < 8; k++) {
        int b = ram[((row & 0x18) | k) << 8 | (row & 7) << 5 | x];
        int ones = popc(b);
        n += (i0 != i1 ? ones : 0) + (p0 != p1 ? 8 - ones : 0);
    }
    return n * weight(row);
}

typedef struct {
    int lo, hi;
} Range;

static int overlaps(int a, int b, const Range *r, int nr)
{
    for (int k = 0; k < nr; k++)
        if (r[k].lo < b && a < r[k].hi)
            return 1;
    return 0;
}

/* The commonest value of seg, the first of equals in the order a Python set of them iterates. */
static int py_set_mode(const u8 *seg, int n);

/* The n bytes of the screen ($4000-$5AFF) whose fill with one value changes the fewest pixels. */
static int best_screen_spot(const u8 *ram, int n, const Range *avoid, int navoid, double *dmg, int *start, int *value)
{
    int found = 0;
    for (int a = SCREEN; a <= 0x5b00 - n; a++) {
        if (overlaps(a, a + n, avoid, navoid))
            continue;
        const u8 *seg = ram + a - SCREEN;
        int vals[3] = {py_set_mode(seg, n), 0, 255};
        double bd = 0;
        int bv = -1;
        for (int j = 0; j < 3; j++) {
            int v = vals[j];
            double d = 0;
            for (int k = 0; k < n; k++)
                if (seg[k] != v)
                    d += damage(ram, a + k, v);
            if (bv < 0 || d < bd || (d == bd && v < bv))
                bd = d, bv = v;
        }
        if (!found || bd < *dmg) {
            *dmg = bd, *start = a, *value = bv, found = 1;
            if (bd == 0)
                break;
        }
    }
    return found;
}

/* CPython's set of small ints: the order max(set(seg), key=seg.count) sees them in. */
static int py_set_mode(const u8 *seg, int n)
{
    int count[256] = {0};
    for (int k = 0; k < n; k++)
        count[seg[k]]++;
    /* build the set as CPython does: open addressing, linear probes, perturbation, resizes */
    int size = 8, fill = 0, table[2048];
    for (int k = 0; k < size; k++)
        table[k] = -1;
    for (int k = 0; k < n; k++) {
        int key = seg[k], mask = size - 1;
        size_t perturb = key, i = key & mask;
        int there = 0;
        for (;;) {
            int probes = (int)(i + 9 <= (size_t)mask ? 9 : 0), j = (int)i;
            int stop = 0;
            for (;;) {
                if (table[j] == -1) {
                    stop = 1;
                    break;
                }
                if (table[j] == key) {
                    there = 1;
                    stop = 1;
                    break;
                }
                if (probes-- <= 0)
                    break;
                j++;
            }
            if (stop) {
                i = j;
                break;
            }
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & mask;
        }
        if (there)
            continue;
        table[i] = key;
        fill++;
        if (fill * 5 < mask * 3)
            continue;
        /* resize to used * 4, reinserting in the old table's order */
        int newsize = 8;
        while (newsize <= fill * 4)
            newsize <<= 1;
        int old[2048], oldsize = size;
        memcpy(old, table, sizeof(int) * oldsize);
        size = newsize;
        for (int q = 0; q < size; q++)
            table[q] = -1;
        for (int q = 0; q < oldsize; q++) {
            if (old[q] < 0)
                continue;
            int key2 = old[q], m2 = size - 1;
            size_t pt = key2, i2 = key2 & m2;
            for (;;) {
                int done = 0;
                if (table[i2] == -1)
                    break;
                if (i2 + 9 <= (size_t)m2) {
                    for (int j = 1; j <= 9; j++)
                        if (table[i2 + j] == -1) {
                            i2 += j;
                            done = 1;
                            break;
                        }
                    if (done)
                        break;
                }
                pt >>= 5;
                i2 = (i2 * 5 + 1 + pt) & m2;
            }
            table[i2] = key2;
        }
    }
    int best = -1;
    for (int k = 0; k < size; k++)
        if (table[k] >= 0 && (best < 0 || count[table[k]] > count[best]))
            best = table[k];
    return best;
}

/* ------------------------------------------------------------------ the plan */

typedef struct {
    int a, b, v;
} Run;

/* Runs of one value at least n long in ram[0..len), outside avoid: longest first. */
static int runs(const u8 *ram, int len, int n, const Range *avoid, int navoid, Run *out, int maxout)
{
    int nout = 0, i = 0;
    while (i < len) {
        int j = i;
        while (j < len && ram[j] == ram[i])
            j++;
        Range pieces[16], next[16];
        int np = 1;
        pieces[0].lo = i + SCREEN, pieces[0].hi = j + SCREEN;
        for (int k = 0; k < navoid; k++) {
            int nn = 0;
            for (int q = 0; q < np; q++) {
                int x = pieces[q].lo, y = pieces[q].hi;
                int y1 = y < avoid[k].lo ? y : avoid[k].lo, x2 = x > avoid[k].hi ? x : avoid[k].hi;
                if (y1 - x > 0)
                    next[nn].lo = x, next[nn++].hi = y1;
                if (y - x2 > 0)
                    next[nn].lo = x2, next[nn++].hi = y;
            }
            memcpy(pieces, next, sizeof(Range) * nn);
            np = nn;
        }
        for (int q = 0; q < np; q++)
            if (pieces[q].hi - pieces[q].lo >= n && nout < maxout)
                out[nout].a = pieces[q].lo, out[nout].b = pieces[q].hi, out[nout++].v = ram[i];
        i = j;
    }
    /* stable, longest first */
    for (int k = 1; k < nout; k++) {
        Run r = out[k];
        int q = k - 1;
        while (q >= 0 && out[q].b - out[q].a < r.b - r.a) {
            out[q + 1] = out[q];
            q--;
        }
        out[q + 1] = r;
    }
    return nout;
}

/* The shortest W = [w0, r0) whose packed bytes, ending e bytes into R (at least ZX0's delta, at most
   DW), leave room for X's packed bytes at its start. */
static int fit_w(const u8 *ram, int r0, int xz_len, int lo_bound, int *w0_out, const ZEntry **wz_out, int *e_out)
{
    int w = xz_len + 8;
    for (int k = 0; k < 24; k++) {
        int w0 = r0 - w;
        if (w0 < lo_bound)
            return 0;
        const ZEntry *z = zx0(ram + w0 - SCREEN, r0 - w0, 0);
        int e = z->delta > xz_len + z->out.n - w ? z->delta : xz_len + z->out.n - w;
        if (e <= DW) {
            *w0_out = w0, *wz_out = z, *e_out = e;
            return 1;
        }
        int w2 = xz_len + z->out.n - DW + 16;
        w = w + 16 > w2 ? w + 16 : w2;
    }
    return 0;
}

/* T-states dzx0_standard takes to unpack z bytes to n, measured on the core from contended RAM. */
static long unpack_t(long n, long z)
{
    return 21 * n + 100 * z;
}

typedef struct {
    int at;
    Buf data;
} Block;

typedef struct {
    const Snap *snap;
    int drv_max, b2_len;
    int t0, t_n;
    char t_where[96], r_where[96];
    double damage, t_damage;
    int x0, x1, dres, r0, nr, w0, wz_at, b2_at, fill;
    Buf xz, wz;
    Buf L;
    char mode[48];
    char options[5][48];
    double option_s[5];
    int noptions;
    Block blocks[16];
    int pauses[16], nblocks;
    char banks_out[256];
    Ops ops;
    Buf stub;
    int drv_len, drv_packed;
} Plan;

static void add_block(Plan *p, int at, const u8 *d, int n, int pause)
{
    if (p->nblocks == 16)
        die("internal: too many blocks");
    p->blocks[p->nblocks].at = at;
    p->blocks[p->nblocks].data = bdup(d, n);
    p->pauses[p->nblocks++] = pause;
}

static int driver_max(const Snap *s)
{
    Ops o = {0};
    if (s->m128) {
        for (int k = 0; k < 6; k++)
            op_add(&o, OP_LOAD, 1, 0, 1), op_add(&o, OP_PAGE, 0, 0, 0), op_add(&o, OP_UNPACK, 1, 1, 0);
        op_add(&o, OP_PAGE, 0, 0, 0);
    }
    op_add(&o, OP_LOAD, 1, 0, 1), op_add(&o, OP_LOAD, 1, 0, 1), op_add(&o, OP_UNPACK, 1, 1, 0);
    op_add(&o, OP_COPY, 1, 1, 1), op_add(&o, OP_UNPACK, 1, 1, 0);
    if (s->m128)
        op_add(&o, OP_PAGE1FFD, 0, 0, 0), op_add(&o, OP_PAGE, 0, 0, 0);
    if (s->has_ay)
        op_add(&o, OP_AY, 0, 0, 0);
    Buf b = x_code(0x8000, 0x8400, &o, 0x4000);
    free(o.v);
    free(b.d);
    return b.n;
}

/* hi packed to unpack in place, all but its last k bytes */
static const ZEntry *pack_top(const u8 *hi, int n, int quick, int *k_out)
{
    int k = 0;
    for (;;) {
        const ZEntry *z = zx0(hi, n - k, quick);
        if (z->delta <= k) {
            *k_out = k;
            return z;
        }
        k = z->delta;
    }
}

typedef struct {
    const char *name;
    Block b[2];
    int nb;
    Ops steps;
    long unpack;
} ViewOpt;

static long view_cost(const ViewOpt *o)
{
    long c = 0;
    for (int k = 0; k < o->nb; k++)
        c += block_t(o->b[k].data.d, o->b[k].data.n);
    return c + (long)GAP_MS * 3500 * (o->nb - 1) + o->unpack;
}

static Buf cat(const u8 *a, int na, const u8 *b, int nb)
{
    Buf r = {0};
    putn(&r, a, na);
    putn(&r, b, nb);
    return r;
}

static void plan(Plan *p, const Snap *snap, int quick)
{
    const u8 *ram = snap->ram;
    memset(p, 0, sizeof *p);
    p->snap = snap;
    int m128 = snap->m128, pb = m128 ? snap->p7ffd & 7 : 0;
    /* the top of the RAM to load as the 48K view: on a 128K with bank 5 or 2 at $C000, that bank is
       loaded at its own address, and the view stops at $C000 */
    int top = m128 && (pb == 2 || pb == 5) ? 0xc000 : TOP;
    int xtop = m128 ? 0xc000 : TOP;            /* X: uncontended on every model, never paged out */
    p->drv_max = driver_max(snap);
    {
        Buf b = b2_code(0x6000, snap, 0x8000, 0x5000, 0x5100, 0x6000, 100, 0, 0x7000, 0);
        p->b2_len = b.n;
        free(b.d);
    }

    /* T: just below SP if there is RAM there */
    int sp = snap->sp ? snap->sp : TOP;
    int n = t_len(snap, 1);
    if (SCREEN + n <= sp && sp <= top) {
        p->t0 = sp - n;
        strcpy(p->t_where, "below SP");
    } else if (sp > top && sp - n - (pb == 5 ? 0x8000 : 0x4000) >= SCREEN) {
        n = t_len(snap, 0);                     /* the same bytes of bank 5 or 2, at their own address */
        p->t0 = sp - n - (pb == 5 ? 0x8000 : 0x4000);
        snprintf(p->t_where, sizeof p->t_where, "below SP, in bank %d at its own address", pb);
    } else {
        /* the screen, where n bytes of anything would show least: every bit changed, at worst */
        n = t_len(snap, 0);
        static double worst[0x1b00];
        for (int a = SCREEN; a < 0x5b00; a++)
            worst[a - SCREEN] = damage(ram, a, ram[a - SCREEN] ^ 0xff);
        int best = 0;
        double bs = 0;
        for (int k = 0; k <= 0x1b00 - n; k++) {
            double s = 0;
            for (int q = 0; q < n; q++)
                s += worst[k + q];
            if (k == 0 || s < bs)
                bs = s, best = k;
        }
        p->t0 = SCREEN + best;
        snprintf(p->t_where, sizeof p->t_where, "in the screen, as SP %04x has no RAM below it", snap->sp);
    }
    p->t_n = t_len(snap, p->t0 + n == sp);
    Range T = {p->t0, p->t0 + p->t_n};
    if (T.lo <= snap->pc && snap->pc < T.hi)
        die("the snapshot's PC is in the bytes below its SP");

    int dres = DRES0, settled = 0;
    const ZEntry *lo_z = NULL, *hi_z = NULL;
    int x0 = 0, x1 = 0, nlo = 0, nhi = 0;
    for (int iter = 0; iter < 4 && !settled; iter++) {
        int nx = dres + p->drv_max + XSTACK;
        /* X: the uncontended window of that size whose bytes pack best, clear of T */
        int cand[2048], key[2048], nc = 0;
        for (int a = 0x8000; a <= xtop - nx; a += 32)
            if (!(a < T.hi && T.lo < a + nx))
                cand[nc++] = a;
        if (!(xtop - nx < T.hi && T.lo < xtop))
            cand[nc++] = xtop - nx;
        for (int k = 0; k < nc; k++)
            key[k] = deflate_len(ram + cand[k] - SCREEN, nx);
        for (int k = 1; k < nc; k++) {          /* stable sort by key */
            int c = cand[k], kk = key[k], q = k - 1;
            while (q >= 0 && key[q] > kk) {
                cand[q + 1] = cand[q], key[q + 1] = key[q];
                q--;
            }
            cand[q + 1] = c, key[q + 1] = kk;
        }
        if (!nc)
            die("no room for the loader");
        ZJob xj[4];
        int nxj = nc < 4 ? nc : 4;
        for (int k = 0; k < nxj; k++)
            xj[k].data = ram + cand[k] - SCREEN, xj[k].n = nx, xj[k].quick = 0;
        zx0_many(xj, nxj);
        int bi = 0;
        for (int k = 1; k < nxj; k++)
            if (xj[k].r->out.n < xj[bi].r->out.n)
                bi = k;
        x0 = cand[bi];
        x1 = x0 + nx;
        const ZEntry *xz = xj[bi].r;
        Range X = {x0, x1};

        /* R, with W before it: a run of one value, else the screen */
        int nr = DW + p->b2_len, found = 0, r0 = 0, fill = 0, w0 = 0, dw = 0;
        const ZEntry *wz = NULL;
        double dmg = 0;
        Range XT[2] = {X, T};
        Run rs[4096];
        int nrs = runs(ram, top - SCREEN, nr, XT, 2, rs, 4096);
        for (int k = 0; k < nrs && k < 16 && !found; k++) {
            int rr0 = rs[k].b - nr, bound = SCREEN;
            for (int q = 0; q < 2; q++)
                if (XT[q].hi <= rr0 && XT[q].hi > bound)
                    bound = XT[q].hi;
            if (fit_w(ram, rr0, xz->out.n, bound, &w0, &wz, &dw)) {
                found = 1, r0 = rr0, fill = rs[k].v, dmg = 0;
                snprintf(p->r_where, sizeof p->r_where, "in a run of %d bytes of %d", rs[k].b - rs[k].a, rs[k].v);
            }
        }
        Range avoid[256] = {X, T};
        int navoid = 2;
        while (!found) {
            double d;
            int a, v;
            if (navoid == 256 || !best_screen_spot(ram, nr, avoid, navoid, &d, &a, &v))
                die("no room for the finishing code and X's bytes");
            int bound = SCREEN;
            for (int q = 0; q < 2; q++)
                if (XT[q].hi <= a && XT[q].hi > bound)
                    bound = XT[q].hi;
            if (fit_w(ram, a, xz->out.n, bound, &w0, &wz, &dw)) {
                found = 1, r0 = a, fill = v, dmg = d;
                snprintf(p->r_where, sizeof p->r_where, "in the screen%s",
                         d == 0 ? ", where the fill changes no pixel" : "");
            }
            avoid[navoid].lo = a, avoid[navoid++].hi = a + nr;
        }
        nr = dw + p->b2_len;                    /* R as long as W's tail turned out to need */
        if (dmg) {
            dmg = 0;
            for (int a = r0; a < r0 + nr; a++)
                dmg += damage(ram, a, fill);
        }
        p->damage = dmg, p->fill = fill;
        p->x0 = x0, p->x1 = x1, p->dres = dres, p->r0 = r0, p->nr = nr, p->w0 = w0;
        free(p->xz.d), free(p->wz.d);
        p->xz = bdup(xz->out.d, xz->out.n);
        p->wz = bdup(wz->out.d, wz->out.n);
        p->wz_at = r0 + dw - wz->out.n, p->b2_at = r0 + dw;

        /* the image to load: W holds X's bytes and its own, packed; R the finishing code; T its end */
        int m1;
        Buf tc = t_code(snap, p->t0, &m1);
        if (!strncmp(p->t_where, "in the screen", 13)) {
            p->t_damage = 0;
            for (int k = 0; k < tc.n; k++)
                p->t_damage += damage(ram, p->t0 + k, tc.d[k]);
        }
        int after = 1 + 2 * (nr - 1) + m1;      /* M1s after LD R,A: JP T, the LDIR's, T's own */
        int rv = (snap->r & 0x80) | ((snap->r - after) & 0x7f);
        Buf b2 = b2_code(p->b2_at, snap, x0, w0, p->wz_at, r0, nr, fill, p->t0, rv);
        if (b2.n != p->b2_len || tc.n != p->t_n)
            die("internal: B2 or T changed length");
        free(p->L.d);
        p->L = bdup(ram, 49152);
        u8 *L = p->L.d;
        memset(L + w0 - SCREEN, 0, p->wz_at - w0);
        memcpy(L + w0 - SCREEN, p->xz.d, p->xz.n);
        memcpy(L + p->wz_at - SCREEN, p->wz.d, p->wz.n);
        memcpy(L + p->b2_at - SCREEN, b2.d, b2.n);
        memcpy(L + p->t0 - SCREEN, tc.d, tc.n);
        free(b2.d), free(tc.d);

        nlo = x0 - SCREEN, nhi = top - x1;
        ZJob j[2] = {{L, nlo, quick, NULL}, {L + x1 - SCREEN, nhi, quick, NULL}};
        zx0_many(j, nhi ? 2 : 1);
        lo_z = j[0].r;
        hi_z = nhi ? j[1].r : NULL;
        if (lo_z->delta <= dres) {
            settled = 1;
            break;
        }
        dres = lo_z->delta;
        printf("the low block needs %d bytes past its end: planning again\n", dres);
    }
    if (!settled)
        die("the plan did not settle");
    const u8 *lo = p->L.d, *hi = p->L.d + x1 - SCREEN;
    int nloz = lo_z->out.n, nhiz = hi_z ? hi_z->out.n : 0;

    /* the view's blocks: packed or not, whichever loads and unpacks sooner */
    int end = x0 + dres;
    ViewOpt opts[5];
    int no = 0;
    memset(opts, 0, sizeof opts);
    {
        ViewOpt *o = &opts[no++];
        o->name = "as is";
        o->b[o->nb].at = SCREEN, o->b[o->nb++].data = bdup(lo, nlo);
        if (nhi)
            o->b[o->nb].at = x1, o->b[o->nb++].data = bdup(hi, nhi);
    }
    if (nloz + nhiz <= end - SCREEN) {          /* one block: [hi_z | lo_z], ending at x0 + DRES */
        ViewOpt *o = &opts[no++];
        int a = end - nloz - nhiz;
        o->name = "both packed, one block";
        o->b[o->nb].at = a, o->b[o->nb++].data = cat(nhiz ? hi_z->out.d : NULL, nhiz, lo_z->out.d, nloz);
        if (nhi)
            op_add(&o->steps, OP_UNPACK, a, x1, 0);
        op_add(&o->steps, OP_UNPACK, a + nhiz, SCREEN, 0);
        o->unpack = unpack_t(nlo, nloz) + unpack_t(nhi, nhiz);
    }
    if (nhi) {
        ViewOpt *o = &opts[no++];
        o->name = "low packed, high as is";
        o->b[o->nb].at = end - nloz, o->b[o->nb++].data = bdup(lo_z->out.d, nloz);
        o->b[o->nb].at = x1, o->b[o->nb++].data = bdup(hi, nhi);
        op_add(&o->steps, OP_UNPACK, end - nloz, SCREEN, 0);
        o->unpack = unpack_t(nlo, nloz);
        /* the high block packed in place at the top: its last k bytes (ZX0's delta) can't be
           unpacked there, so they come in the low block and are copied up after */
        int k;
        const ZEntry *hz = pack_top(hi, nhi, quick, &k);
        int a = end - nloz - k;
        if (a >= SCREEN) {
            o = &opts[no++];
            o->name = "both packed, two blocks";
            o->b[o->nb].at = a, o->b[o->nb++].data = cat(hi + nhi - k, k, lo_z->out.d, nloz);
            o->b[o->nb].at = top - hz->out.n, o->b[o->nb++].data = bdup(hz->out.d, hz->out.n);
            op_add(&o->steps, OP_UNPACK, top - hz->out.n, x1, 0);
            if (k)
                op_add(&o->steps, OP_COPY, a, top - k, k);
            op_add(&o->steps, OP_UNPACK, a + k, SCREEN, 0);
            o->unpack = unpack_t(nlo, nloz) + unpack_t(nhi, hz->out.n);
        }
        if (k <= dres) {
            o = &opts[no++];
            o->name = "high packed, low as is";
            o->b[o->nb].at = SCREEN, o->b[o->nb++].data = cat(lo, nlo, hi + nhi - k, k);
            o->b[o->nb].at = top - hz->out.n, o->b[o->nb++].data = bdup(hz->out.d, hz->out.n);
            op_add(&o->steps, OP_UNPACK, top - hz->out.n, x1, 0);
            if (k)
                op_add(&o->steps, OP_COPY, x0, top - k, k);
            o->unpack = unpack_t(nhi, hz->out.n);
        }
    }
    int bo = 0;
    long bc = 0;
    for (int k = 0; k < no; k++) {
        long c = view_cost(&opts[k]);
        snprintf(p->options[k], sizeof p->options[k], "%s", opts[k].name);
        p->option_s[k] = c / 3.5e6;
        if (k == 0 || c < bc)
            bc = c, bo = k;
    }
    p->noptions = no;
    snprintf(p->mode, sizeof p->mode, "%s", opts[bo].name);
    ViewOpt *view = &opts[bo];

    /* a 128K's other banks first, each paged in at $C000: packed ones staged below X, as many to a
       block as fit, and unpacked from there; the rest straight to $C000 */
    if (m128) {
        int extra[6], ne = 0;
        static const int order[6] = {0, 1, 3, 4, 6, 7};
        for (int k = 0; k < 6; k++)
            if (order[k] != pb)
                extra[ne++] = order[k];
        ZJob bj[6];
        for (int k = 0; k < ne; k++)
            bj[k].data = snap->banks[extra[k]], bj[k].n = BANK, bj[k].quick = quick;
        zx0_many(bj, ne);
        int group[6], ng = 0, size = 0;
        char *bo_s = p->banks_out;
        for (int k = 0; k <= ne; k++) {
            int b = k < ne ? extra[k] : -1;
            const ZEntry *z = k < ne ? bj[k].r : NULL;
            int packs = z && block_t(z->out.d, z->out.n) + unpack_t(BANK, z->out.n) < block_t(snap->banks[b], BANK);
            if (k == ne || (packs && size + z->out.n > x0 - SCREEN)) {
                if (ng) {                       /* flush */
                    Buf blob = {0};
                    for (int q = 0; q < ng; q++)
                        putn(&blob, bj[group[q]].r->out.d, bj[group[q]].r->out.n);
                    op_add(&p->ops, OP_LOAD, SCREEN, 0, blob.n);
                    int at = SCREEN;
                    double ms = 0;
                    for (int q = 0; q < ng; q++) {
                        const ZEntry *gz = bj[group[q]].r;
                        op_add(&p->ops, OP_PAGE, 0x10 | extra[group[q]], 0, 0);
                        op_add(&p->ops, OP_UNPACK, at, 0xc000, 0);
                        at += gz->out.n;
                        ms += unpack_t(BANK, gz->out.n) / 3500.0;
                    }
                    add_block(p, SCREEN, blob.d, blob.n, GAP_MS + (int)(ms * 1.2));
                    free(blob.d);
                    ng = 0;
                }
                size = 0;
                if (k == ne)
                    break;
            }
            int len = (int)strlen(p->banks_out);
            if (packs) {
                group[ng++] = k;
                size += z->out.n;
                snprintf(bo_s + len, sizeof p->banks_out - len, "%s%d: %d packed", len ? ", " : "", b, z->out.n);
            } else {
                op_add(&p->ops, OP_PAGE, 0x10 | b, 0, 0);
                op_add(&p->ops, OP_LOAD, 0xc000, 0, BANK);
                add_block(p, 0xc000, snap->banks[b], BANK, GAP_MS);
                snprintf(bo_s + len, sizeof p->banks_out - len, "%s%d: as is", len ? ", " : "", b);
            }
        }
        op_add(&p->ops, OP_PAGE, 0x10 | (pb != 2 && pb != 5 ? pb : 0), 0, 0);
    }
    for (int k = 0; k < view->nb; k++)
        op_add(&p->ops, OP_LOAD, view->b[k].at, 0, view->b[k].data.n);
    for (int k = 0; k < view->steps.n; k++) {
        op_add(&p->ops, 0, 0, 0, 0);
        p->ops.v[p->ops.n - 1] = view->steps.v[k];
    }
    for (int k = 0; k < view->nb; k++)
        add_block(p, view->b[k].at, view->b[k].data.d, view->b[k].data.n, GAP_MS);
    if (m128) {
        /* the snapshot's paging: $1FFD's ROM bit (a 128K's ROM 1 is a +3's ROM 3), then $7FFD */
        int rom = snap->p1ffd >= 0 ? snap->p1ffd & 4 : snap->p7ffd >> 2 & 4;
        op_add(&p->ops, OP_PAGE1FFD, rom, 0, 0);
        op_add(&p->ops, OP_PAGE, snap->p7ffd, 0, 0);
    }
    if (snap->has_ay) {
        op_add(&p->ops, OP_AY, 0, 0, 0);
        memcpy(p->ops.v[p->ops.n - 1].ay, snap->ay, 16);
        p->ops.v[p->ops.n - 1].sel = snap->ay_sel;
    }
    for (int k = 0; k < no; k++) {
        for (int q = 0; q < opts[k].nb; q++)
            free(opts[k].b[q].data.d);
        free(opts[k].steps.v);
    }
}

/* The loader for a plan: p->stub, the REM line's code. */
static void build(Plan *p)
{
    int xcode = p->x0 + p->dres;
    Buf drv = x_code(xcode, p->x1, &p->ops, p->b2_at);
    if (drv.n > p->drv_max)
        die("internal: the driver is longer than planned");
    const ZEntry *z = zx0(drv.d, drv.n, 0);
    int use_zx0 = z->out.n + 68 + 4 < drv.n;
    p->stub = stub_code(xcode, use_zx0 ? &z->out : &drv, use_zx0, p->snap->m128);
    p->drv_len = drv.n;
    p->drv_packed = use_zx0 ? z->out.n : 0;
    free(drv.d);
}

/* ------------------------------------------------------------------ the tape */

typedef struct {
    const char *rom;            /* the ROM blocks' timing */
    int header, basic, end;     /* pauses, ms */
} Layout;

typedef struct {
    int pilot, header_pilot, data_pilot, sync1, sync2, zero, one;
} RomTiming;

static const RomTiming STANDARD = {2168, 8063, 3223, 667, 735, 855, 1710};
static const RomTiming F10 = {2168, 3229, 2583, 667, 735, 580, 1500};

typedef struct {
    int dig;                    /* 0: a ROM block */
    Buf payload;
    int pause_ms;
    Pulses pulses;
} Item;

typedef struct {
    RomTiming t;
    Item items[24];
    int n;
} Tape;

static void tape_rom(Tape *tp, const u8 *blk, int n, int pause)
{
    Item *it = &tp->items[tp->n++];
    memset(it, 0, sizeof *it);
    it->payload = bdup(blk, n);
    it->pause_ms = pause;
    int pilot = blk[0] < 0x80 ? tp->t.header_pilot : tp->t.data_pilot;
    for (int k = 0; k < pilot; k++)
        pp(&it->pulses, tp->t.pilot);
    pp(&it->pulses, tp->t.sync1);
    pp(&it->pulses, tp->t.sync2);
    for (int i = 0; i < n; i++)
        for (int b = 7; b >= 0; b--) {
            int q = blk[i] >> b & 1 ? tp->t.one : tp->t.zero;
            pp(&it->pulses, q);
            pp(&it->pulses, q);
        }
}

static void tape_dig(Tape *tp, const u8 *d, int n, int pause)
{
    Item *it = &tp->items[tp->n++];
    memset(it, 0, sizeof *it);
    it->dig = 1;
    it->payload = bdup(d, n);
    it->pause_ms = pause;
    it->pulses = dig_pulses(d, n);
}

static void with_check(Buf *b)
{
    int c = 0;
    for (int i = 0; i < b->n; i++)
        c ^= b->d[i];
    put(b, c);
}

/* The program name: its first 10 characters, Latin-1, padded with spaces. */
static void name10(const char *name, u8 out[10])
{
    int k = 0;
    const u8 *s = (const u8 *)name;
    while (*s && k < 10) {
        int c = *s++;
        if (c >= 0x80) {                        /* UTF-8 */
            int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
            int cp = c & (0x3f >> more);
            for (int q = 0; q < more && (*s & 0xc0) == 0x80; q++)
                cp = cp << 6 | (*s++ & 0x3f);
            c = cp < 256 ? cp : '?';
        }
        out[k++] = (u8)c;
    }
    while (k < 10)
        out[k++] = ' ';
}

static void tape_of(Tape *tp, const Plan *p, const char *name, const Layout *lay)
{
    memset(tp, 0, sizeof *tp);
    tp->t = !strcmp(lay->rom, "F10") ? F10 : STANDARD;
    Buf prog = {0};                             /* 1 REM stub, then line 2 */
    put(&prog, 0), put(&prog, 1), put2(&prog, p->stub.n + 2);
    put(&prog, 0xea);
    putn(&prog, p->stub.d, p->stub.n);
    put(&prog, 0x0d);
    if (p->stub.n + 2 > 0xffff)
        die("line 1 is too long");
    putn(&prog, BASIC_LINE2, sizeof BASIC_LINE2);
    Buf h = {0};
    u8 nm[10];
    name10(name, nm);
    put(&h, 0), put(&h, 0), putn(&h, nm, 10), put2(&h, prog.n), put2(&h, 2), put2(&h, prog.n);
    with_check(&h);
    Buf d = {0};
    put(&d, 0xff);
    putn(&d, prog.d, prog.n);
    with_check(&d);
    tape_rom(tp, h.d, h.n, lay->header);
    tape_rom(tp, d.d, d.n, lay->basic);
    free(prog.d), free(h.d), free(d.d);
    for (int k = 0; k < p->nblocks; k++)
        tape_dig(tp, p->blocks[k].data.d, p->blocks[k].data.n, k == p->nblocks - 1 ? lay->end : p->pauses[k]);
}

static void write_file(const char *path, const Buf *b)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b->d, 1, b->n, f) != (size_t)b->n || fclose(f))
        die("can't write %s", path);
}

static void write_tzx(const Tape *tp, const char *path)
{
    Buf o = {0};
    putn(&o, (const u8 *)"ZXTape!\x1a\x01\x14", 10);
    for (int i = 0; i < tp->n; i++) {
        const Item *it = &tp->items[i];
        int pause = it->pause_ms;
        if (!it->dig) {
            /* as a turbo block, so that emulators play it in real time and run on into A1 */
            int first = pause < 0xffff ? pause : 0xffff;
            put(&o, 0x11);
            put2(&o, tp->t.pilot), put2(&o, tp->t.sync1), put2(&o, tp->t.sync2), put2(&o, tp->t.zero);
            put2(&o, tp->t.one), put2(&o, it->payload.d[0] < 0x80 ? tp->t.header_pilot : tp->t.data_pilot);
            put(&o, 8), put2(&o, first);
            put_le(&o, it->payload.n, 3);
            putn(&o, it->payload.d, it->payload.n);
            pause -= first;
        } else {
            for (int k = 0; k < it->pulses.n; k += 255) {
                int m = it->pulses.n - k < 255 ? it->pulses.n - k : 255;
                put(&o, 0x13), put(&o, m);
                for (int q = 0; q < m; q++)
                    put2(&o, it->pulses.p[k + q]);
            }
        }
        while (pause > 0) {
            int m = pause < 0xffff ? pause : 0xffff;
            put(&o, 0x20), put2(&o, m);
            pause -= m;
        }
    }
    write_file(path, &o);
    free(o.d);
}

static void pzx_block(Buf *o, const char *tag, const Buf *data)
{
    putn(o, (const u8 *)tag, 4);
    put_le(o, data->n, 4);
    putn(o, data->d, data->n);
}

static void write_pzx(const Tape *tp, const char *path)
{
    Buf o = {0}, b = {0};
    put(&b, 1), put(&b, 0);
    pzx_block(&o, "PZXT", &b);
    int level = -1, in_pause = 0;
    for (int i = 0; i < tp->n; i++) {
        const Item *it = &tp->items[i];
        if (it->pulses.n) {
            /* a block that follows a low pulse directly starts with a zero-length pulse */
            int lead0 = level == 0 && !in_pause, n = it->pulses.n + lead0;
            b.n = 0;
            for (int k = 0; k < n;) {
                int d = lead0 && k == 0 ? 0 : it->pulses.p[k - lead0], run = 1;
                while (k + run < n && it->pulses.p[k + run - lead0] == d)
                    run++;
                k += run;
                while (run > 0) {
                    int c = run < 0x7fff ? run : 0x7fff;
                    if (c > 1 || d >= 0x8000)
                        put2(&b, 0x8000 | c);
                    if (d >= 0x8000)
                        put2(&b, 0x8000 | d >> 16), put2(&b, d & 0xffff);
                    else
                        put2(&b, d);
                    run -= c;
                }
            }
            pzx_block(&o, "PULS", &b);
            level = (n - 1) % 2, in_pause = 0;
        }
        long t = (long)it->pause_ms * 3500;
        if (t > 0) {
            if (!in_pause)
                level = level >= 0 ? 1 - level : 0;
            in_pause = 1;
        }
        while (t > 0) {
            long m = t < 0x7fffffff ? t : 0x7fffffff;
            b.n = 0;
            put_le(&b, (uint32_t)m | (uint32_t)level << 31, 4);
            pzx_block(&o, "PAUS", &b);
            t -= m;
        }
    }
    write_file(path, &o);
    free(o.d), free(b.d);
}

/* ---- WAV: every edge a band-limited step at its exact time, precompensated so that the wave
   crosses zero where the format says (as zx-p4-tape's sim/digital.py) */

#define W_CUTOFF 0.45
#define W_HALF 24
#define W_BETA 7.0
#define STEP_RES 256

static double *step_tab, *imp_tab;
static int tab_len;

static double bessel_i0(double x)
{
    double s = 1.0, t = 1.0;
    int k = 1;
    while (t > 1e-12 * s) {
        double y = x / (2 * k);
        t *= y * y;
        s += t;
        k += 1;
    }
    return s;
}

static double kaiser(double x, double half, double beta)
{
    double r = x / half;
    if (fabs(r) >= 1)
        return 0.0;
    return bessel_i0(beta * sqrt(1 - r * r)) / bessel_i0(beta);
}

static double sinc_lp(double x, double fc)
{
    if (x == 0)
        return 2 * fc;
    return sin(2 * M_PI * fc * x) / (M_PI * x);
}

static void step_tables(void)
{
    int n = 2 * W_HALF * STEP_RES;
    double dx = 1.0 / STEP_RES, acc = 0.0;
    tab_len = n + 1;
    step_tab = xmalloc(tab_len * sizeof(double));
    imp_tab = xmalloc(tab_len * sizeof(double));
    step_tab[0] = 0.0;
    double prev = sinc_lp(-W_HALF, W_CUTOFF) * kaiser(-W_HALF, W_HALF, W_BETA);
    for (int i = 1; i <= n; i++) {
        double x = -W_HALF + i * dx;
        double v = sinc_lp(x, W_CUTOFF) * kaiser(x, W_HALF, W_BETA);
        acc += (prev + v) * dx / 2;
        step_tab[i] = acc;
        prev = v;
    }
    for (int i = 0; i <= n; i++)
        step_tab[i] = step_tab[i] / acc;
    imp_tab[0] = imp_tab[n] = 0.0;
    for (int i = 1; i < n; i++)
        imp_tab[i] = (step_tab[i + 1] - step_tab[i - 1]) * STEP_RES / 2;
}

/* Move the edges between two non-zero levels so that the wave crosses the middle where pos says. */
static void precompensate(double *p, const double *levels, int n)
{
    const double half = W_HALF;
    int last = tab_len - 1;
    double *target = xmalloc(n * sizeof(double)), *newp = xmalloc(n * sizeof(double));
    double *d = xmalloc(n * sizeof(double));
    memcpy(target, p, n * sizeof(double));
    for (int i = 0; i < n; i++)
        d[i] = levels[i + 1] - levels[i];
    for (int round = 0; round < 6; round++) {
        double worst = 0.0;
        memcpy(newp, p, n * sizeof(double));
        int lo = 0;
        for (int i = 1; i < n - 1; i++) {
            double a = levels[i], b = levels[i + 1];
            if (!a || !b)
                continue;
            double t = target[i];
            while (p[lo] < t - half)
                lo++;
            double y = levels[lo] - (a + b) / 2, dy = 0.0;
            for (int j = lo; j < n && p[j] < t + half; j++) {
                double u = (t - p[j] + half) * STEP_RES;
                int iu = (int)u;
                if (iu >= last) {
                    y += d[j];
                } else {
                    double f = u - iu;
                    y += d[j] * (step_tab[iu] + (step_tab[iu + 1] - step_tab[iu]) * f);
                    dy += d[j] * (imp_tab[iu] + (imp_tab[iu + 1] - imp_tab[iu]) * f);
                }
            }
            if (dy) {
                double err = -y / dy;
                newp[i] = p[i] - err;
                if (fabs(err) > worst)
                    worst = fabs(err);
            }
        }
        memcpy(p, newp, n * sizeof(double));
        if (worst < 1e-4)
            break;
    }
    free(target), free(newp), free(d);
}

typedef struct {
    int16_t *s;
    long n, cap;
} Samples;

static void sput(Samples *o, int v)
{
    if (o->n == o->cap) {
        o->cap = o->cap ? 2 * o->cap : 1 << 20;
        o->s = realloc(o->s, o->cap * sizeof(int16_t));
        if (!o->s) {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    o->s[o->n++] = (int16_t)v;
}

static void render(Samples *o, const Pulses *pl, int rate)
{
    const double amplitude = 0.5, lead = 0.002, tail = 0.002, half = W_HALF;
    int np = pl->n + 1;
    double *pos = xmalloc(np * sizeof(double)), *levels = xmalloc((np + 1) * sizeof(double));
    double k = (double)rate / CLOCK, t = lead * rate;
    pos[0] = t;
    for (int i = 0; i < pl->n; i++) {
        t += pl->p[i] * k;
        pos[i + 1] = t;
    }
    long n = (long)(pos[np - 1] + tail * rate) + 1;
    levels[0] = 0.0;
    for (int i = 0; i < pl->n; i++)
        levels[i + 1] = i % 2 == 0 ? amplitude : -amplitude;
    levels[np] = 0.0;
    precompensate(pos, levels, np);
    double *x = xmalloc(n * sizeof(double));
    int j = 0;
    double cur = 0.0;
    for (long q = 0; q < n; q++) {
        while (j < np && pos[j] <= q) {
            j++;
            cur = levels[j];
        }
        x[q] = cur;
    }
    int last = tab_len - 1;
    for (int i = 0; i < np; i++) {
        double p = pos[i], dl = levels[i + 1] - levels[i];
        if (!dl)
            continue;
        long k0 = (long)floor(p - half) + 1, k1 = (long)ceil(p + half);
        if (k0 < 0)
            k0 = 0;
        if (k1 > n)
            k1 = n;
        for (long q = k0; q < k1; q++) {
            double u = ((double)q - p + half) * STEP_RES, s;
            int iu = (int)u;
            if (iu >= last) {
                s = 1.0;
            } else {
                double f = u - iu;
                s = step_tab[iu] + (step_tab[iu + 1] - step_tab[iu]) * f;
            }
            x[q] += dl * (s - (q >= p ? 1.0 : 0.0));
        }
    }
    const int qmax = 32767;
    for (long q = 0; q < n; q++) {
        double r = nearbyint(x[q] * qmax);
        if (r > qmax || r < -qmax)
            die("samples clipped: lower the amplitude");
        sput(o, (int)r);
    }
    free(pos), free(levels), free(x);
}

static void write_wav(const Tape *tp, const char *path, int rate)
{
    step_tables();
    Samples s = {0};
    for (int i = 0; i < tp->n; i++) {
        const Item *it = &tp->items[i];
        if (it->pulses.n)
            render(&s, &it->pulses, rate);
        if (it->pause_ms) {
            long m = (long)((double)((long)it->pause_ms * rate) / 1000);
            for (long q = 0; q < m; q++)
                sput(&s, 0);
        }
    }
    Buf o = {0};
    long pcm = s.n * 2;
    putn(&o, (const u8 *)"RIFF", 4), put_le(&o, 36 + pcm, 4), putn(&o, (const u8 *)"WAVEfmt ", 8);
    put_le(&o, 16, 4), put_le(&o, 1, 2), put_le(&o, 1, 2), put_le(&o, rate, 4), put_le(&o, rate * 2, 4);
    put_le(&o, 2, 2), put_le(&o, 16, 2);
    putn(&o, (const u8 *)"data", 4), put_le(&o, pcm, 4);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(o.d, 1, o.n, f) != (size_t)o.n)
        die("can't write %s", path);
    for (long q = 0; q < s.n; q++) {
        u8 b[2] = {(u8)(s.s[q] & 255), (u8)((uint16_t)s.s[q] >> 8)};
        fwrite(b, 1, 2, f);
    }
    if (fclose(f))
        die("can't write %s", path);
    free(o.d), free(s.s);
}

/* ------------------------------------------------------------------ the report */

static void report(const Plan *p, const Tape *tp)
{
    const Snap *s = p->snap;
    long total = 0, rom_t = -1;
    for (int i = 0; i < tp->n; i++) {
        const Item *it = &tp->items[i];
        if (it->dig && rom_t < 0)
            rom_t = total;
        for (int k = 0; k < it->pulses.n; k++)
            total += it->pulses.p[k];
        total += (long)it->pause_ms * 3500;
    }
    printf("snapshot: %s%s, PC %04x, SP %04x, IM %d, interrupts %s", s->m128 ? "128K" : "48K",
           s->pentagon ? " of a Pentagon" : "", s->pc, s->sp, s->im, s->iff1 ? "on" : "off");
    if (s->m128)
        printf(", $7FFD %02x", s->p7ffd);
    if (s->p1ffd >= 0)
        printf(", $1FFD %02x", s->p1ffd);
    printf("%s\n", s->has_ay ? ", AY" : "");
    printf("loader X: %04x-%04x (%d bytes; its own bytes pack to %d)\n", p->x0, p->x1 - 1, p->x1 - p->x0, p->xz.n);
    if (p->drv_packed)
        printf("  code %d bytes, %d packed in the REM line (%d with the stub)\n", p->drv_len, p->drv_packed, p->stub.n);
    else
        printf("  code %d bytes, as is in the REM line (%d with the stub)\n", p->drv_len, p->stub.n);
    printf("W: %04x-%04x (%d bytes, packed to %d, X's bytes with them)\n", p->w0, p->r0 - 1, p->r0 - p->w0, p->wz.n);
    printf("R: %04x-%04x (%d bytes), %s; filled with %d\n", p->r0, p->r0 + p->nr - 1, p->nr, p->r_where, p->fill);
    printf("T: %04x-%04x (%d bytes, %s): left behind\n", p->t0, p->t0 + p->t_n - 1, p->t_n, p->t_where);
    printf("blocks: ");
    for (int k = 0; k < p->nblocks; k++)
        printf("%s%d bytes at %04x", k ? ", " : "", p->blocks[k].data.n, p->blocks[k].at);
    printf("\n  the 48K the Z80 sees: %s\n  (estimates: ", p->mode);
    for (int k = 0; k < p->noptions; k++)
        printf("%s%s %.1f s", k ? ", " : "", p->options[k], p->option_s[k]);
    printf(")\n");
    if (p->banks_out[0])
        printf("  banks first: %s\n", p->banks_out);
    printf("tape: %.1f s (ROM stage %.1f s)\n", total / 3500000.0, rom_t / (double)CLOCK);
    if (s->iff1 != s->iff2)
        printf("note: IFF2 differs from IFF1 in the snapshot; it starts with both %s\n", s->iff1 ? "on" : "off");
    if (s->pentagon)
        printf("note: a Pentagon's snapshot: a game that counts on its timing may run differently on a 128K, "
               "+2, +2A or +3\n");
    if (p->damage)
        printf("note: the fill of R changes %.0f weighted pixels of the screen\n", p->damage);
    if (p->t_damage)
        printf("note: T changes %.0f weighted pixels of the screen\n", p->t_damage);
}

/* ------------------------------------------------------------------ main */

static const char USAGE[] =
    "usage: sna2digitaltape SNAPSHOT -o OUT [--rom fast|standard] [--name NAME]\n"
    "                       [--rate HZ | --rate-cd] [--quick] [--target auto|48k|128k]\n"
    "\n"
    "Make a tape from a snapshot (.sna or .z80) of a 48K, 128K, +2, +2A, +3 or Pentagon 128: a\n"
    "ROM-loaded BASIC program, then the snapshot in A1 blocks, which starts the game where the\n"
    "snapshot left it.\n"
    "\n"
    "  -o, --out OUT     the tape: .tzx, .pzx or .wav\n"
    "  --rom             the ROM stage: 'fast' (the default: F10 timing, short pauses) or 'standard'\n"
    "  --name NAME       the program name on the tape (default: from the file name)\n"
    "  --rate HZ         for a .wav (default 48000)\n"
    "  --rate-cd         for a .wav: 44100, as on a CD\n"
    "  --quick           ZX0's quick mode: a little bigger, much sooner\n"
    "  --target          the tape's machine: auto (the default) makes a 128K snapshot's tape for a\n"
    "                    128K, unless its paging is locked as a 48K's; 48k takes the 48K the Z80 sees\n"
    "\n"
    "What is left of the loader afterwards: 20-24 bytes below the snapshot's SP. The report says\n"
    "where everything went. A 128K tape on a 48K stops with 4 Out of memory before it loads anything.\n";

static void usage_error(const char *msg)
{
    fprintf(stderr, "%.*ssna2digitaltape: error: %s\n", (int)(strstr(USAGE, "\n\n") - USAGE) + 1, USAGE, msg);
    exit(2);
}

static const char *ext_of(const char *path)
{
    const char *slash = strrchr(path, '/'), *dot = strrchr(path, '.');
    return dot && (!slash || dot > slash + 1) ? dot : "";
}

int main(int argc, char **argv)
{
    const char *in = NULL, *out = NULL, *rom = "fast", *name = NULL, *target = "auto";
    int rate = 48000, quick = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define VALUE() (i + 1 < argc ? argv[++i] : (usage_error("an option needs a value"), ""))
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            fputs(USAGE, stdout);
            return 0;
        } else if (!strcmp(a, "-o") || !strcmp(a, "--out")) {
            out = VALUE();
        } else if (!strcmp(a, "--rom")) {
            rom = VALUE();
        } else if (!strcmp(a, "--name")) {
            name = VALUE();
        } else if (!strcmp(a, "--rate")) {
            rate = atoi(VALUE());
        } else if (!strcmp(a, "--rate-cd")) {
            rate = 44100;
        } else if (!strcmp(a, "--target")) {
            target = VALUE();
        } else if (!strcmp(a, "--quick")) {
            quick = 1;
        } else if (a[0] == '-' && a[1]) {
            usage_error("unknown option");
        } else if (!in) {
            in = a;
        } else {
            usage_error("one snapshot at a time");
        }
    }
    if (!in || !out)
        usage_error("the snapshot and -o are required");
    if (strcmp(rom, "fast") && strcmp(rom, "standard"))
        usage_error("--rom is fast or standard");
    if (strcmp(target, "auto") && strcmp(target, "48k") && strcmp(target, "128k"))
        usage_error("--target is auto, 48k or 128k");
    if (rate < 8000 || rate > 384000)
        usage_error("--rate is out of range");
    const char *ext = ext_of(out);
    int kind = !strcasecmp(ext, ".tzx") ? 1 : !strcasecmp(ext, ".pzx") ? 2 : !strcasecmp(ext, ".wav") ? 3 : 0;
    if (!kind) {
        fprintf(stderr, "the output must be .tzx, .pzx or .wav\n");
        return 1;
    }
    g_input = in;
    Snap *snap = load(in);
    for_target(snap, target);
    Plan *p = xcalloc(1, sizeof *p);
    plan(p, snap, quick);
    build(p);

    char stem[256];
    if (!name) {
        const char *base = strrchr(in, '/');
        base = base ? base + 1 : in;
        snprintf(stem, sizeof stem, "%s", base);
        char *dot = strrchr(stem, '.');
        if (dot && dot != stem)
            *dot = 0;
        name = stem;
    }
    static const Layout FAST = {"F10", 0, 150, 100}, STD = {"standard", 1000, 1000, 1000};
    Tape *tp = xcalloc(1, sizeof *tp);
    tape_of(tp, p, name, !strcmp(rom, "fast") ? &FAST : &STD);
    if (kind == 1)
        write_tzx(tp, out);
    else if (kind == 2)
        write_pzx(tp, out);
    else
        write_wav(tp, out, rate);
    printf("%s:\n", out);
    report(p, tp);
    return 0;
}
