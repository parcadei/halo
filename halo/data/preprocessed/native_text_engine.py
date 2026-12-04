"""Process-local compiled C99 acceleration for Parquet PLAIN string unpacking, byte-level BPE, and TRL BFD packing.

The native libraries are compiled lazily on first eligible use into a process-private ``TemporaryDirectory`` cleaned up
at process exit (zero cross-process disk caching, zero import-time compilation). Parquet PLAIN unpacking builds as its
own tiny standalone shared library (``-O1``) so dataset loading never blocks on BPE compilation, while the BPE + BFD
shared library compiles its hot and cold translation units in parallel across CPU cores before linking. Every entry
point fails closed to ``None`` on any unsupported schema, tokenizer feature, or compiler absence.
"""

from __future__ import annotations

import atexit
import base64
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa

try:
    import xxhash
except ImportError:
    xxhash = None

# Exact Tekken v15 / Mistral-Small-4 pre-tokenizer Split regex supported by the native C99 state machine.
TEKKEN_V15_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Two-level Unicode 16.0 character-class lookup table matching Rust tokenizers / regex-automata across U+0000..U+10FFFF:
# stage1 (4,352 bytes: block index per 256-codepoint page) + stage2 (17,920 bytes: 140 unique blocks x 128 nibble bytes).
# Classes: 0=OTHER, 1=CR/LF, 2=SPACE(0x20), 3=WS_OTHER, 4=Lu|Lt, 5=Ll, 6=Lm|Lo, 7=M, 8=N.
_UCP16_STAGE1_LEN = 4352
_UCP16_ZLIB_B85 = (
    "c-rk7iGnOOG4N*6qj(K?fETt0iU$G@yp;ia5D{gRo>fpG3Y&f&XnT<MW<c1t>Q7shbka#W>0@Vh-tJ@Sy_w$bP9>E}Ri"
    "%y$x#iX?lPOJRZ+rV~?|A3C-u<5W?RUI){=WBr;Lf`~_@NJf<fC_gEKNV2rk_XwKKZG8(ocWp-gF*=&(6;UJ~#jT7w-G"
    "w{SS;lc`)sR`PGN!4}a;)U-|0SzW$AG&cF4@;?c*xoh={#&J*8#@_SEx{|8U6e)ywj^7Rq)_2ZvBYp|Zf&VTBT^|Sf>="
    "kal#uZNqzz|vp*^2G?fFX7iQ@1?q!U;CB0`L*}*H);CY^yT0EzWl=<|CFYG#z(J+>M!YE|Cav!AOB3#f4#a%)7R|gX*$"
    "0Y@Vfut-){ulz1h{t$$WmjS^oKH8kzrpy!-#A2ROh14sd`29N+*4IKa&U|2weY0B>C&0QWy|2hnhAeLY2h>msvYLda@u"
    "!Bk=s8?N9N#ST_vLr-TmHhgj$8^7`nSk@40l)<YdUb1zTEpzA`zVUvI&z8&lIA3#)Z`wT}Ufu~n9H1_jnZE0RBj=85AV"
    "gm!aE{EORP(DkBjh>F$<cZNT}-mc1m;_VT(A~#%QbMvon5|w*<~?^&9cR&QW6t|ta}NguxOJsVKCVcO(=$Cm`!DwRHfp"
    "(1(YyO9kEsGka+Dhh^E6@FL=Sn0>c4-%t9np#brO7GCjWVT065y*qDJNN@449a6TZBv?LCmd@k@}_~N3~_tbsPlu*khh"
    "*P9j#9yMWnG~j#&@C%9C1z;CzbK;?izt35kVp#2bKtt952$7upW}s4cqOTC<8wwiNl+#bACXaLsAg%!h2)RKM;5g4>+x"
    "a6fUm_(kB@&d`7%Pk!I$*Qk!<=|-3KWo{fGmTp!h}bzP33?e+9F^@k?7IPG?%~3ppC)?)VB{jxX^6Jwb7`>BnAb{s-_`"
    "3m;}o4gEro&s+G7z!`j$I00zaG`^eyG^zQoq|y^g_#*Oog0h(;xEN+@t3^DfS%MpTfTEX}Nqc}icZp}r;DZ*TBsTbF8!"
    "%v-Aw!&mvV;Yz%v3xB)~HcZX#>@^feCh-kPhgvcZHs})MBZTg;YgR6}D~*r4$tjY$dQqErND?Jw00UO8}@_(xj+s?0p{"
    "&9WX`@A<__#O``#%aWfQT!vWWXFn$@Kv6e5oYC(pf6EGxd)3Wv`*BmI_vEJMI0`{uv(4Y1Wj+O`ZdSQ&GV^3g*u=H#=7"
    "i4?Uaz(^2K7{C}HLXNnBQ8Yk$HvC-p6gC#o%Tn%9dUAnGIp+gD+Byw0lzwG1FNd&S-(OFjJsZ%H^fJ;O(zffT~5a_`LQ"
    "I%%!|ePlXi7Ejp+Skk(qf~oGUnbn_$Oj*q>haS>>Zp!~<~LuLbQmW@peBPDYXHc!$(BQQx<oF97WK_%6`CzE0sfnG$s+"
    "*c7^{+e08-Kfj7_#g)mceo)<jd45g$uY|dFgOa$MM-*ZLn==N``2u5od;rm8w#u?&egq`L-VLOa>1hm}cr)l1-K=oh3F"
    "AB29Vut)WOV$W$+S$C=S#E`*?2VtW3^bmQsvT<3E7_&AuH0eap}0Z^tMA{!l%fmwJV2#?Mt4n5O!kUZ<HU6Q4KgLbc}y"
    "S%Y<<@*0GI@Fw!r?4Klc&^~D`Qp$<ITM5H_>`kR4Tao(Qle#WQdjN=eLbgq*l1|mu<YJY;ck9jqKSQRP;bWRea_vIcdg"
    "1!gXA^A65ERP+GEW`ii2AYw4wSvDV7DFCC=IE~!T)9Jz7n+dMh&=l%TlM?@j-1+QFT$7z_;nJe?NWx;k&<ZsOgQ_z<tG"
    "Shog--%3sp65l0MGhB0hV}6M$=63F@pcF+AoXsTZB<k8Quh`2x<Rn@M7R>i|zyW^;n`*{Q~R*=9Z{P8u=Du8fhc;$UG1"
    "R->>I6;!4#7~PHGW83wz4MXDgu+c}~Pwuy;bf<QEc)e|8ilF9=`p^g;7!Rd?RTA1^?{4=mO5Ai-z@P2%woN+W%wBZ4wf"
    "`1icjro9_vYB%99?BO!LM16&!Ku1iP@M<#1$Iq`w!Juy>x+eW58yI<!8vgYbwh6I?0r(XobP+YDz}f>EM!u@@3xovxsX"
    "w#4VF*8L=dc61ys-cxw-_X{Us!)~8;1rChdj{jzr6ZX5p<6q6fCkLa+dur7pNOe=OFSbOu+hHjISnRkC0qR;IY{0>VQM"
    "&w6b{!`-Kd$Gsa?8kWTKAPR1nEgErQ)OI3X2sr*w0~+VatVIFqr^8Z|1t|Q3`EMTM<@4u@A(A#yymTo^arkc$!m{Y9qW"
    "4HNQ1wuRnc2PNJ0|_?^<P|iw@kRss8!$Wa5z`>i*YF)IjZ4q?>-BbIn+*Ow_pvN}bx3(=Th!9IM-+Uw^R1#_V2bT(5-Y"
    "OB0WE)Zfdd{;ulh3_~H=L1ov6SkQzsIaE^O^sAyikWnT>^<OmUdTQt`_(1z%ov&bBd6M1wKMwK4FT9u{+6elSx<VeKzl"
    "(L$w_|}${Q9bvJj*|$=V{LdX#Q6DT;J?_>ZgQX?UK}^0Oh_Ys_r~nXg;JvAPVMAO6U?>2th~=l%`$PBP>?hb~jnG-LEh"
    "8;=Rbh0HJH0G`R1z0|L@MVwDV}kA^&0f%u8+N_h0PGXh9!>FV1>1#5zmKb43b&T!1Un%4+@Y_Hqw{PWK{uV?j#-sgYT<"
    "8ssm&zkw^n|0AR0(;{3K9BJXn$JG>U;mu%4V9aKA4^B(tz+$7|24d&s{B8<?8L@8c+1_|;ePo;_qNXr_NQV7eiwEFLMY"
    "L3hQ^Kqd&jH&uWE1hyW6twdAMLzf|9o$s8Bgj+@XPk$uf<?4Cc+V51nxylsI*BW2alu{RKbA6#xAZ8FF^=#sCBw@;HBe"
    "4ikS;Q?=51yBluH>Bs9?+vh)LyWZcNoy~tUjlOAMl99<`vQUMY^?J231(}X<7I;pzF5<M_z_STyzZp#R{@<(}o;q|-J;"
    "Z&z%;RBRhg*@vepFXAX&LwDC1vv)l%ewH9VDL0iuZJX*2F$jE=@_9#D51E_a(}+@5A8@rp}6KJ54XXKjA>qm*3oXp6Ft"
    "Y&#RMN8SwFRP|NS5dkFINk=A5T{jyc4R6l0DXnDm=XL@V{|7P3tv)TT5_?S4rK6F6U4;WEOn2ZA$fO?JqSACkA$<mu$y"
    "TgErIrqc-nb}3LTYC>e`x@_?yqh4TyU=-3x*dJzE&mr&|LEn*H;nK<ZwTn|{}0ENhgS"
)

_MAX_ENCODE_TASKS = 256
_MAX_NATIVE_THREADS = 32
_INT32_MAX = (1 << 31) - 1
_UINT32_MAX = (1 << 32) - 1

# -------------------- Standalone Tiny Parquet PLAIN Unpacker TU (-O1, ~190 lines) --------------------

_C_PQ_UNPACK_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#if defined(__GNUC__) || defined(__clang__)
#define HALO_EXPORT __attribute__((visibility("default")))
#else
#define HALO_EXPORT
#endif

static inline uint32_t load_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int verify_all_def_ones(const uint8_t *p, size_t start, size_t end, uint32_t n_vals) {
    if (n_vals == 0) return 1;
    if (start >= end) return 0;
    size_t pos = start;
    uint32_t seen = 0;
    while (seen < n_vals && pos < end) {
        uint64_t hdr = 0;
        unsigned shift = 0;
        while (pos < end) {
            uint8_t b = p[pos++];
            hdr |= (uint64_t)(b & 0x7fu) << shift;
            if (!(b & 0x80u)) break;
            shift += 7;
            if (shift > 35) return 0;
        }
        if (hdr & 1ULL) {
            uint64_t groups = hdr >> 1;
            uint64_t n = groups * 8;
            if (pos + groups > end) return 0;
            uint64_t need = (uint64_t)(n_vals - seen);
            uint64_t take = n < need ? n : need;
            uint64_t full = take >> 3;
            for (uint64_t g = 0; g < full; g++) {
                if (p[pos + g] != 0xffu) return 0;
            }
            unsigned rem = (unsigned)(take & 7ULL);
            if (rem) {
                uint8_t mask = (uint8_t)((1u << rem) - 1u);
                if ((p[pos + full] & mask) != mask) return 0;
            }
            pos += (size_t)groups;
            seen += (uint32_t)take;
        } else {
            uint64_t run = hdr >> 1;
            if (pos >= end || p[pos++] != 1u) return 0;
            uint64_t rem = (uint64_t)(n_vals - seen);
            seen += (uint32_t)(run < rem ? run : rem);
        }
    }
    return seen == n_vals;
}

typedef struct {
    const uint8_t *const *ptrs;
    const uint32_t *lens;
    const uint32_t *n_vals;
    uint32_t *data_pos;
    int64_t *byte_counts;
    int64_t *byte_starts;
    int64_t *row_starts;
    uint8_t *out_data;
    void *out_offs;
    int is_large;
    int has_def;
    int n_pages;
    int next_page;
    int err;
} PqUnpackPool;

static void *pq_pass2_worker(void *arg) {
    PqUnpackPool *pool = (PqUnpackPool *)arg;
    int32_t *offs32 = pool->is_large ? NULL : (int32_t *)pool->out_offs;
    int64_t *offs64 = pool->is_large ? (int64_t *)pool->out_offs : NULL;
    for (;;) {
        int i = __sync_fetch_and_add(&pool->next_page, 1);
        if (i >= pool->n_pages) break;
        const uint8_t *raw = pool->ptrs[i];
        uint32_t uncomp = pool->lens[i];
        uint32_t nv = pool->n_vals[i];
        uint32_t pos = pool->data_pos[i];
        int64_t out_b = pool->byte_starts[i];
        int64_t out_r = pool->row_starts[i];
        for (uint32_t k = 0; k < nv; k++) {
            if (pos + 4 > uncomp) { __sync_or_and_fetch(&pool->err, 1); return NULL; }
            uint32_t slen = load_u32_le(raw + pos);
            pos += 4;
            if (pos + slen > uncomp) { __sync_or_and_fetch(&pool->err, 1); return NULL; }
            if (slen) {
                memcpy(pool->out_data + out_b, raw + pos, slen);
                out_b += slen;
                pos += slen;
            }
            out_r++;
            if (pool->is_large) offs64[out_r] = out_b;
            else offs32[out_r] = (int32_t)out_b;
        }
        if (pos != uncomp || out_b != pool->byte_starts[i] + pool->byte_counts[i]) {
            __sync_or_and_fetch(&pool->err, 1);
            return NULL;
        }
    }
    return NULL;
}

HALO_EXPORT int64_t unpack_single_plain_page(
    const uint8_t *raw,
    uint32_t uncomp,
    uint32_t nv,
    int has_def,
    int is_large,
    uint8_t *out_data,
    int64_t out_cap,
    void *out_offs
) {
    uint32_t pos = 0;
    if (has_def) {
        if (uncomp < 4u) return -1;
        uint32_t def_len = load_u32_le(raw);
        pos = 4u + def_len;
        if (pos > uncomp || !verify_all_def_ones(raw, 4u, pos, nv)) return -1;
    }
    int64_t rem = (int64_t)uncomp - (int64_t)pos - 4LL * (int64_t)nv;
    if (rem < 0 || rem > out_cap || (!is_large && rem > 2147483647LL)) return -1;
    int32_t *offs32 = is_large ? NULL : (int32_t *)out_offs;
    int64_t *offs64 = is_large ? (int64_t *)out_offs : NULL;
    if (is_large) offs64[0] = 0;
    else offs32[0] = 0;
    int64_t out_b = 0;
    for (uint32_t k = 0; k < nv; k++) {
        if (pos + 4u > uncomp) return -1;
        uint32_t slen = load_u32_le(raw + pos);
        pos += 4u;
        if (pos + slen > uncomp) return -1;
        if (slen) {
            memcpy(out_data + out_b, raw + pos, slen);
            out_b += slen;
            pos += slen;
        }
        if (is_large) offs64[k + 1u] = out_b;
        else offs32[k + 1u] = (int32_t)out_b;
    }
    return (pos == uncomp && out_b == rem) ? out_b : -1;
}

HALO_EXPORT int64_t unpack_plain_pages_mt(
    const uint8_t *const *ptrs,
    const uint32_t *lens,
    const uint32_t *n_vals,
    int n_pages,
    int has_def,
    int is_large,
    int64_t init_row,
    int64_t init_byte,
    int64_t out_cap,
    uint8_t *out_data,
    void *out_offs,
    int n_threads
) {
    if (n_pages <= 0) return init_byte;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_pages) n_threads = n_pages;
    if (n_threads > 32) n_threads = 32;

    uint32_t *data_pos = (uint32_t *)malloc((size_t)n_pages * sizeof(uint32_t));
    int64_t *byte_counts = (int64_t *)malloc((size_t)n_pages * sizeof(int64_t));
    int64_t *byte_starts = (int64_t *)malloc((size_t)n_pages * sizeof(int64_t));
    int64_t *row_starts = (int64_t *)malloc((size_t)n_pages * sizeof(int64_t));
    if (!data_pos || !byte_counts || !byte_starts || !row_starts) {
        free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
        return -1;
    }

    int64_t bc = init_byte;
    int64_t rc = init_row;
    for (int i = 0; i < n_pages; i++) {
        const uint8_t *raw = ptrs[i];
        uint32_t uncomp = lens[i];
        uint32_t nv = n_vals[i];
        uint32_t pos = 0;
        if (has_def) {
            if (uncomp < 4) {
                free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
                return -1;
            }
            uint32_t def_len = load_u32_le(raw);
            pos = 4 + def_len;
            if (pos > uncomp || !verify_all_def_ones(raw, 4, pos, nv)) {
                free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
                return -1;
            }
        }
        int64_t rem = (int64_t)uncomp - (int64_t)pos - 4LL * (int64_t)nv;
        if (rem < 0) {
            free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
            return -1;
        }
        data_pos[i] = pos;
        byte_counts[i] = rem;
        byte_starts[i] = bc;
        row_starts[i] = rc;
        bc += rem;
        rc += nv;
    }
    if (bc > out_cap || (!is_large && bc > 2147483647LL)) {
        free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
        return -1;
    }

    PqUnpackPool pool = {
        ptrs, lens, n_vals, data_pos, byte_counts, byte_starts, row_starts,
        out_data, out_offs, is_large, has_def, n_pages, 0, 0
    };
    pthread_t ths[32];
    if (n_threads == 1) {
        pq_pass2_worker(&pool);
    } else {
        for (int t = 0; t < n_threads; t++) pthread_create(&ths[t], NULL, pq_pass2_worker, &pool);
        for (int t = 0; t < n_threads; t++) pthread_join(ths[t], NULL);
    }
    int err = pool.err;
    free(data_pos); free(byte_counts); free(byte_starts); free(row_starts);
    return err ? -1 : bc;
}
"""

# -------------------- Shared Header for 4 Parallel BPE/BFD Translation Units --------------------

_C_BPE_COMMON_H = r"""
#ifndef HALO_BPE_COMMON_H
#define HALO_BPE_COMMON_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#if defined(__GNUC__) || defined(__clang__)
#define HALO_EXPORT __attribute__((visibility("default")))
#else
#define HALO_EXPORT
#endif

/* 128-bit multiply-xor-shift wyhash-style hash (~0.25 cycles/byte on 64-bit CPUs). */
static inline uint64_t hash_bytes(const uint8_t *p, uint32_t len) {
    uint64_t h = 0xa0761d6478bd642fULL ^ ((uint64_t)len * 0xe7037ed1a0b428dbULL);
    uint32_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        __uint128_t r = (__uint128_t)(h ^ w) * 0x8ebc6af09c88c6e3ULL;
        h = (uint64_t)r ^ (uint64_t)(r >> 64);
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        uint32_t rem = len - i;
        if (rem >= 4) {
            uint32_t w4;
            memcpy(&w4, p + i, 4);
            tail = (uint64_t)w4;
            i += 4;
            rem -= 4;
        }
        for (uint32_t k = 0; k < rem; k++) {
            tail |= ((uint64_t)p[i + k]) << (32u + (k << 3));
        }
        __uint128_t r = (__uint128_t)(h ^ tail) * 0x589965cc75374cc3ULL;
        h = (uint64_t)r ^ (uint64_t)(r >> 64);
    }
    return h ? h : 1ULL;
}

static inline uint64_t hash_u64(uint64_t x) {
    x *= 0x9e3779b97f4a7c15ULL;
    return x ^ (x >> 32);
}

static inline uint64_t pack_le8_fast(const uint8_t *p, size_t len, const uint8_t *buf_end) {
    if (p + 8 <= buf_end) {
        uint64_t v;
        memcpy(&v, p, 8);
        return v & (~0ULL >> ((8u - (unsigned)len) << 3));
    }
    uint64_t v = 0;
    for (size_t i = 0; i < len; i++) {
        v |= ((uint64_t)p[i]) << (i << 3);
    }
    return v;
}

static inline uint8_t ucp_class_slow(uint32_t cp, const uint8_t *s1, const uint8_t *s2) {
    if (cp >= 0x110000u) return 0;
    uint32_t blk = s1[cp >> 8];
    uint8_t byte = s2[(blk << 7) | ((cp & 0xffu) >> 1)];
    return (cp & 1u) ? (byte >> 4) : (byte & 0xfu);
}

static inline uint32_t decode_utf8(const uint8_t *p, size_t len, size_t *step) {
    uint8_t c0 = p[0];
    if (c0 < 0x80u) { *step = 1; return c0; }
    if ((c0 & 0xe0u) == 0xc0u && len >= 2) {
        *step = 2;
        return ((uint32_t)(c0 & 0x1fu) << 6) | (uint32_t)(p[1] & 0x3fu);
    }
    if ((c0 & 0xf0u) == 0xe0u && len >= 3) {
        *step = 3;
        return ((uint32_t)(c0 & 0x0fu) << 12) | ((uint32_t)(p[1] & 0x3fu) << 6) | (uint32_t)(p[2] & 0x3fu);
    }
    if ((c0 & 0xf8u) == 0xf0u && len >= 4) {
        *step = 4;
        return ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3fu) << 12) |
               ((uint32_t)(p[2] & 0x3fu) << 6) | (uint32_t)(p[3] & 0x3fu);
    }
    *step = 1;
    return 0xfffdu;
}

typedef struct {
    uint64_t key_or_hash;
    uint32_t id;
    uint32_t meta; /* [31:24] len (0=empty, 1..255), [23:0] arena offset when len > 8 */
} VocabSlot;

typedef struct {
    uint64_t key;         /* UINT64_MAX = empty */
    uint64_t rank_merged; /* [63:32] rank, [31:0] merged id; UINT64_MAX = empty */
} MergeSlot;

typedef struct {
    int32_t next[256];
    int32_t tok_id;
} TrieNode;

typedef struct {
    uint8_t *vocab_arena;
    size_t vocab_arena_len;
    VocabSlot *vocab_ht;
    uint32_t vocab_mask;

    MergeSlot *merge_ht;
    uint32_t merge_mask;

    uint32_t byte_to_id[256];
    uint32_t vocab_size;
    int ignore_merges;

    uint8_t added_first[256];
    uint8_t added_triggers[4];
    int n_added_triggers;
    TrieNode *trie;
    int trie_len;
    int trie_cap;

    uint8_t byte_cls[256]; /* 0..8 for ASCII 0..127, 9 for non-ASCII 128..255 */
    uint8_t *ucp_s1;
    uint8_t *ucp_s2;

    int16_t gpt2_u2b[512];
} BpeModel;

/* Per-thread 32 KB cache-line-aligned L1d direct-mapped 1-2 token cache checked before L3 vocab_ht. */
#define L1_BITS 11u
#define L1_SLOTS (1u << L1_BITS)
#define L1_TOK1_BIT (1u << 27)
#define L1_TOK1_MASK (L1_TOK1_BIT - 1u)

typedef struct {
    uint64_t kh;        /* Exact little-endian packed bytes (0-padded above len) */
    uint32_t tok0;      /* First output token ID */
    uint32_t len_tok1;  /* [31:28] len in 2..8 (0=empty), [27] has_tok1, [26:0] tok1 */
} L1Slot;

/* Per-thread 256 KB cache-line-aligned L2 direct-mapped 1-2 token cache for 9..16 byte pieces. */
#define L2G_BITS 13u
#define L2G_SLOTS (1u << L2G_BITS)

typedef struct {
    uint64_t lo;        /* Exact bytes [0..7] */
    uint64_t hi;        /* Exact bytes [len-8..len-1] (covers full piece since len <= 16) */
    uint32_t tok0;      /* First output token ID */
    uint32_t len_tok1;  /* [31:28] len-8 in 1..8 (0=empty), [27] has_tok1, [26:0] tok1 */
    uint64_t _pad;      /* Pad to 32 bytes so no slot crosses a 64-byte cache line */
} L2Gt8Slot;

#define BC_SLOTS 4096u
#define BC_MASK (BC_SLOTS - 1u)
#define BC_STR_CAP 524288u
#define BC_TOK_CAP 262144u

typedef struct {
    uint64_t kh;
    uint32_t tok_off;
    uint32_t meta; /* [31:26] slen (1..32), [25:20] tlen (1..63), [19:0] str_off */
} BpeCacheSlot;

typedef struct {
    L1Slot *l1;
    void *l1_raw;
    L2Gt8Slot *l2g;
    void *l2g_raw;
    BpeCacheSlot slots[BC_SLOTS];
    uint8_t *str_a;
    size_t slen;
    uint32_t *tok_a;
    size_t tlen;
} BpeCache;

typedef struct {
    uint32_t *data;
    size_t len, cap;
    int err;
} TokBuf;

static inline int tb_ensure(TokBuf *tb, size_t extra) {
    if (tb->len + extra > tb->cap) {
        size_t nc = tb->cap ? tb->cap * 2 : 65536;
        while (nc < tb->len + extra) nc *= 2;
        uint32_t *grown = (uint32_t *)realloc(tb->data, nc * sizeof(uint32_t));
        if (!grown) { tb->err = 1; return 0; }
        tb->data = grown;
        tb->cap = nc;
    }
    return 1;
}

static inline uint32_t vocab_lookup_le8_hashed(const BpeModel *m, uint64_t packed, uint32_t len, uint64_t h) {
    uint32_t slot = (uint32_t)h & m->vocab_mask;
    for (;;) {
        const VocabSlot *s = &m->vocab_ht[slot];
        uint32_t slen = s->meta >> 24;
        if (slen == 0) return UINT32_MAX;
        if (slen == len && s->key_or_hash == packed) return s->id;
        slot = (slot + 1u) & m->vocab_mask;
    }
}

static inline uint32_t vocab_lookup_le8(const BpeModel *m, uint64_t packed, uint32_t len) {
    return vocab_lookup_le8_hashed(m, packed, len, hash_u64(packed ^ ((uint64_t)len << 56)));
}

static inline uint32_t vocab_lookup_gt8(const BpeModel *m, const uint8_t *p, uint32_t len, uint64_t h) {
    if (len > 255u) return UINT32_MAX;
    uint32_t slot = (uint32_t)h & m->vocab_mask;
    for (;;) {
        const VocabSlot *s = &m->vocab_ht[slot];
        uint32_t slen = s->meta >> 24;
        if (slen == 0) return UINT32_MAX;
        if (slen == len && s->key_or_hash == h &&
            memcmp(m->vocab_arena + (s->meta & 0xffffffu), p, len) == 0) {
            return s->id;
        }
        slot = (slot + 1u) & m->vocab_mask;
    }
}

static inline uint32_t vocab_lookup_any(const BpeModel *m, const uint8_t *p, uint32_t len) {
    if (len == 0 || len > 255u) return UINT32_MAX;
    if (len <= 8u) {
        uint64_t v = 0;
        for (uint32_t i = 0; i < len; i++) v |= ((uint64_t)p[i]) << (i << 3);
        return vocab_lookup_le8(m, v, len);
    }
    return vocab_lookup_gt8(m, p, len, hash_bytes(p, len));
}

static inline int merge_lookup(const BpeModel *m, uint32_t a, uint32_t b, uint32_t *out_rank, uint32_t *out_merged) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t slot = (uint32_t)hash_u64(key) & m->merge_mask;
    for (;;) {
        const MergeSlot *s = &m->merge_ht[slot];
        if (s->key == UINT64_MAX) return 0;
        if (s->key == key) {
            uint64_t rm = s->rank_merged;
            *out_rank = (uint32_t)(rm >> 32);
            *out_merged = (uint32_t)rm;
            return 1;
        }
        slot = (slot + 1u) & m->merge_mask;
    }
}

BpeCache *bpe_bc_alloc(void);
void bpe_bc_free(BpeCache *bc);
size_t tekken_next_piece_slow(const BpeModel *m, const uint8_t *s, size_t len, size_t pos);
void bpe_encode_long_piece(const BpeModel *m, const uint8_t *p, size_t len, TokBuf *out);
void bpe_encode_piece_miss(
    const BpeModel *m, const uint8_t *p, size_t len, uint64_t kh, uint64_t prod, uint32_t l1_idx,
    BpeCache *bc, TokBuf *out
);
void bpe_encode_span_no_added(
    const BpeModel *m, const uint8_t *s, size_t len, const uint8_t *buf_end,
    BpeCache *bc, TokBuf *out, size_t stop_at
);
void bpe_encode_doc(
    const BpeModel *m, const uint8_t *s, size_t len, const uint8_t *buf_end,
    BpeCache *bc, TokBuf *out, size_t stop_at
);

static inline void bpe_encode_piece_fast(
    const BpeModel *m, const uint8_t *p, size_t len, const uint8_t *buf_end, BpeCache *bc, TokBuf *out
) {
    if (len == 0u) return;
    if (len == 1u) {
        out->data[out->len++] = m->byte_to_id[p[0]];
        return;
    }
    if (len <= 8u) {
        uint64_t kh = pack_le8_fast(p, len, buf_end);
        uint64_t prod = (kh ^ ((uint64_t)len << 56)) * 0x9e3779b97f4a7c15ULL;
        uint32_t l1_idx = (uint32_t)(prod >> (64u - L1_BITS));
        const L1Slot *l1s = &bc->l1[l1_idx];
        uint32_t lt1 = l1s->len_tok1;
        if (l1s->kh == kh && (lt1 >> 28) == (uint32_t)len) {
            /* Safe: bpe_encode_doc reserves >= remaining doc bytes (len >= 2) at out->data + out->len. */
            out->data[out->len] = l1s->tok0;
            out->data[out->len + 1] = lt1 & L1_TOK1_MASK;
            out->len += 1u + ((lt1 >> 27) & 1u);
            return;
        }
        bpe_encode_piece_miss(m, p, len, kh, prod, l1_idx, bc, out);
        return;
    }
    bpe_encode_piece_miss(m, p, len, 0ULL, 0ULL, 0u, bc, out);
}

#endif
"""

# -------------------- TU 1: Parallel tokenizer.json Loader (-O1) --------------------

_C_BPE_LOAD_SOURCE = r"""
#include "bpe_common.h"

static void init_gpt2_u2b(int16_t tbl[512]) {
    for (int i = 0; i < 512; i++) tbl[i] = -1;
    uint8_t used[256];
    memset(used, 0, sizeof(used));
    for (int b = 33; b <= 126; b++) { tbl[b] = (int16_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { tbl[b] = (int16_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { tbl[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!used[b]) tbl[256 + n++] = (int16_t)b;
    }
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int decode_json_gpt2_span(
    const uint8_t *buf, size_t start, size_t limit, int stop_at_quote,
    size_t *out_next, const int16_t u2b[512], uint8_t *out, int out_cap
) {
    size_t p = start;
    int o = 0;
    while (p < limit) {
        uint8_t c = buf[p];
        if (stop_at_quote && c == '"') {
            *out_next = p + 1;
            return o;
        }
        uint32_t cp;
        if (c == '\\') {
            p++;
            if (p >= limit) return -1;
            uint8_t esc = buf[p++];
            if (esc == '"') cp = '"';
            else if (esc == '\\') cp = '\\';
            else if (esc == '/') cp = '/';
            else if (esc == 'b') cp = '\b';
            else if (esc == 'f') cp = '\f';
            else if (esc == 'n') cp = '\n';
            else if (esc == 'r') cp = '\r';
            else if (esc == 't') cp = '\t';
            else if (esc == 'u') {
                if (p + 4 > limit) return -1;
                int h0 = hex_val(buf[p]), h1 = hex_val(buf[p + 1]);
                int h2 = hex_val(buf[p + 2]), h3 = hex_val(buf[p + 3]);
                if ((h0 | h1 | h2 | h3) < 0) return -1;
                cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
            } else {
                return -1;
            }
        } else if (c < 0x80u) {
            cp = c;
            p++;
        } else {
            size_t step = 0;
            cp = decode_utf8(buf + p, limit - p, &step);
            p += step;
        }
        if (cp >= 512u || u2b[cp] < 0 || o >= out_cap) return -1;
        out[o++] = (uint8_t)u2b[cp];
    }
    if (!stop_at_quote) {
        *out_next = p;
        return o;
    }
    return -1;
}

typedef struct {
    uint32_t off;
    uint32_t len;
    uint32_t id;
} RawVocabItem;

typedef struct {
    const uint8_t *buf;
    size_t start, end;
    const uint8_t *added_id_bitmap;
    uint32_t max_added_id;
    const int16_t *u2b;
    uint8_t *arena;
    size_t arena_len, arena_cap;
    RawVocabItem *items;
    uint32_t n_items, items_cap;
    uint32_t max_id;
    int err;
} VocabParseJob;

static void *vocab_parse_worker(void *arg) {
    VocabParseJob *j = (VocabParseJob *)arg;
    const uint8_t *buf = j->buf;
    size_t p = j->start, end = j->end;
    j->arena_cap = (end - p) + 1024;
    j->arena = (uint8_t *)malloc(j->arena_cap);
    j->items_cap = 16384;
    j->items = (RawVocabItem *)malloc(j->items_cap * sizeof(RawVocabItem));
    if (!j->arena || !j->items) { j->err = 1; return NULL; }
    uint8_t tmp[4096];
    while (p < end) {
        while (p < end && buf[p] != '"') p++;
        if (p >= end) break;
        p++;
        size_t save_p = p;
        int blen = decode_json_gpt2_span(buf, p, end, 1, &p, j->u2b, tmp, (int)sizeof(tmp));
        if (blen < 0) {
            p = save_p;
            while (p < end) {
                if (buf[p] == '\\') { p += 2; continue; }
                if (buf[p] == '"') { p++; break; }
                p++;
            }
        }
        while (p < end && buf[p] != ':') p++;
        if (p >= end) break;
        p++;
        while (p < end && (buf[p] == ' ' || buf[p] == '\t' || buf[p] == '\r' || buf[p] == '\n')) p++;
        if (p >= end || buf[p] < '0' || buf[p] > '9') { j->err = 1; return NULL; }
        uint64_t id64 = 0;
        while (p < end && buf[p] >= '0' && buf[p] <= '9') {
            id64 = id64 * 10ULL + (uint64_t)(buf[p++] - '0');
            if (id64 > 2147483647ULL) { j->err = 1; return NULL; }
        }
        uint32_t id = (uint32_t)id64;
        if (id > j->max_id) j->max_id = id;
        int is_added = (id <= j->max_added_id) && ((j->added_id_bitmap[id >> 3] >> (id & 7)) & 1);
        if (is_added) continue;
        if (blen <= 0 || blen > 255) { j->err = 1; return NULL; }
        if (j->arena_len + (size_t)blen > j->arena_cap) {
            j->arena_cap = (j->arena_cap + (size_t)blen) * 2;
            j->arena = (uint8_t *)realloc(j->arena, j->arena_cap);
            if (!j->arena) { j->err = 1; return NULL; }
        }
        if (j->n_items >= j->items_cap) {
            j->items_cap *= 2;
            j->items = (RawVocabItem *)realloc(j->items, j->items_cap * sizeof(RawVocabItem));
            if (!j->items) { j->err = 1; return NULL; }
        }
        uint32_t off = (uint32_t)j->arena_len;
        memcpy(j->arena + off, tmp, (size_t)blen);
        j->arena_len += (size_t)blen;
        j->items[j->n_items++] = (RawVocabItem){off, (uint32_t)blen, id};
    }
    return NULL;
}

typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged;
} RawMerge;

typedef struct {
    const BpeModel *m;
    const uint8_t *buf;
    size_t start, end;
    int is_array_format;
    uint32_t rank_start;
    uint32_t count;
    RawMerge *out;
    int err;
} MergeParseJob;

static void *merge_count_worker(void *arg) {
    MergeParseJob *j = (MergeParseJob *)arg;
    const uint8_t *buf = j->buf;
    size_t p = j->start, end = j->end;
    uint32_t cnt = 0;
    if (j->is_array_format) {
        while (p < end) {
            if (buf[p] == '[') {
                cnt++;
                p++;
                int in_str = 0;
                while (p < end) {
                    uint8_t c = buf[p++];
                    if (in_str) {
                        if (c == '\\') { if (p < end) p++; }
                        else if (c == '"') in_str = 0;
                    } else {
                        if (c == '"') in_str = 1;
                        else if (c == ']') break;
                    }
                }
            } else {
                p++;
            }
        }
    } else {
        while (p < end) {
            if (buf[p] == '"') {
                cnt++;
                p++;
                while (p < end) {
                    if (buf[p] == '\\') { p += 2; continue; }
                    if (buf[p] == '"') { p++; break; }
                    p++;
                }
            } else {
                p++;
            }
        }
    }
    j->count = cnt;
    return NULL;
}

static void *merge_parse_worker(void *arg) {
    MergeParseJob *j = (MergeParseJob *)arg;
    const uint8_t *buf = j->buf;
    size_t p = j->start, end = j->end;
    j->out = (RawMerge *)malloc((size_t)(j->count + 1) * sizeof(RawMerge));
    if (!j->out) { j->err = 1; return NULL; }
    uint32_t rank = j->rank_start;
    uint32_t idx = 0;
    uint8_t ab[4096];

    if (j->is_array_format) {
        while (p < end) {
            while (p < end && buf[p] != '[') p++;
            if (p >= end) break;
            p++;
            while (p < end && buf[p] != '"') p++;
            if (p >= end) { j->err = 1; return NULL; }
            p++;
            int la = decode_json_gpt2_span(buf, p, end, 1, &p, j->m->gpt2_u2b, ab, 2048);
            if (la <= 0) { j->err = 1; return NULL; }
            while (p < end && buf[p] != '"') p++;
            if (p >= end) { j->err = 1; return NULL; }
            p++;
            int lb = decode_json_gpt2_span(buf, p, end, 1, &p, j->m->gpt2_u2b, ab + la, 2048);
            if (lb <= 0) { j->err = 1; return NULL; }
            while (p < end && buf[p] != ']') p++;
            if (p < end) p++;

            uint32_t ida = vocab_lookup_any(j->m, ab, (uint32_t)la);
            uint32_t idb = vocab_lookup_any(j->m, ab + la, (uint32_t)lb);
            uint32_t idab = vocab_lookup_any(j->m, ab, (uint32_t)(la + lb));
            if (ida == UINT32_MAX || idb == UINT32_MAX || idab == UINT32_MAX) {
                j->err = 1;
                return NULL;
            }
            j->out[idx++] = (RawMerge){((uint64_t)ida << 32) | (uint64_t)idb, rank++, idab};
        }
    } else {
        while (p < end) {
            while (p < end && buf[p] != '"') p++;
            if (p >= end) break;
            p++;
            size_t sp = p;
            while (sp < end && buf[sp] != ' ' && buf[sp] != '"') {
                if (buf[sp] == '\\') { sp += 2; continue; }
                sp++;
            }
            if (sp >= end || buf[sp] != ' ') { j->err = 1; return NULL; }
            size_t dummy = p;
            int la = decode_json_gpt2_span(buf, p, sp, 0, &dummy, j->m->gpt2_u2b, ab, 2048);
            p = sp + 1;
            int lb = decode_json_gpt2_span(buf, p, end, 1, &p, j->m->gpt2_u2b, ab + la, 2048);
            if (la <= 0 || lb <= 0) { j->err = 1; return NULL; }
            uint32_t ida = vocab_lookup_any(j->m, ab, (uint32_t)la);
            uint32_t idb = vocab_lookup_any(j->m, ab + la, (uint32_t)lb);
            uint32_t idab = vocab_lookup_any(j->m, ab, (uint32_t)(la + lb));
            if (ida == UINT32_MAX || idb == UINT32_MAX || idab == UINT32_MAX) {
                j->err = 1;
                return NULL;
            }
            j->out[idx++] = (RawMerge){((uint64_t)ida << 32) | (uint64_t)idb, rank++, idab};
        }
    }
    if (idx != j->count) { j->err = 1; return NULL; }
    return NULL;
}

static size_t snap_vocab_boundary(const uint8_t *buf, size_t pos, size_t end) {
    while (pos + 1 < end) {
        if (buf[pos] == ',' && (buf[pos + 1] == '\n' || buf[pos + 1] == '\r')) return pos + 2;
        pos++;
    }
    return end;
}

static size_t snap_merge_boundary(const uint8_t *buf, size_t pos, size_t end, int is_array_format) {
    if (is_array_format) {
        while (pos + 2 < end) {
            if (buf[pos] == ']' && buf[pos + 1] == ',' && (buf[pos + 2] == '\n' || buf[pos + 2] == '\r')) {
                return pos + 3;
            }
            pos++;
        }
        return end;
    }
    while (pos + 1 < end) {
        if (buf[pos] == ',' && (buf[pos + 1] == '\n' || buf[pos + 1] == '\r')) return pos + 2;
        pos++;
    }
    return end;
}

static int trie_add(BpeModel *m, const uint8_t *s, int len, int32_t id) {
    if (len <= 0) return 0;
    m->added_first[s[0]] = 1;
    int cur = 0;
    for (int i = 0; i < len; i++) {
        uint8_t c = s[i];
        int nxt = m->trie[cur].next[c];
        if (nxt < 0) {
            if (m->trie_len >= m->trie_cap) {
                m->trie_cap *= 2;
                TrieNode *grown = (TrieNode *)realloc(m->trie, (size_t)m->trie_cap * sizeof(TrieNode));
                if (!grown) return -1;
                m->trie = grown;
            }
            nxt = m->trie_len++;
            memset(m->trie[nxt].next, -1, sizeof(m->trie[nxt].next));
            m->trie[nxt].tok_id = -1;
            m->trie[cur].next[c] = nxt;
        }
        cur = nxt;
    }
    if (m->trie[cur].tok_id < 0) m->trie[cur].tok_id = id;
    return 0;
}

HALO_EXPORT void bpe_free(void *handle) {
    BpeModel *m = (BpeModel *)handle;
    if (!m) return;
    free(m->vocab_arena);
    free(m->vocab_ht);
    free(m->merge_ht);
    free(m->trie);
    free(m->ucp_s1);
    free(m->ucp_s2);
    free(m);
}

typedef struct {
    BpeModel *m;
    const VocabParseJob *vj;
    size_t arena_base;
} VocabInsertJob;

static void *vocab_insert_worker(void *arg) {
    VocabInsertJob *ij = (VocabInsertJob *)arg;
    BpeModel *m = ij->m;
    const VocabParseJob *vj = ij->vj;
    size_t a_cur = ij->arena_base;
    uint32_t mask = m->vocab_mask;
    VocabSlot *ht = m->vocab_ht;
    for (uint32_t k = 0; k < vj->n_items; k++) {
        RawVocabItem it = vj->items[k];
        const uint8_t *kp = vj->arena + it.off;
        if (it.len == 1u) m->byte_to_id[kp[0]] = it.id;
        uint64_t kh, h;
        uint32_t aoff = 0;
        if (it.len <= 8u) {
            kh = 0;
            for (uint32_t i = 0; i < it.len; i++) kh |= ((uint64_t)kp[i]) << (i << 3);
            h = hash_u64(kh ^ ((uint64_t)it.len << 56));
        } else {
            aoff = (uint32_t)a_cur;
            memcpy(m->vocab_arena + aoff, kp, it.len);
            a_cur += it.len;
            kh = hash_bytes(kp, it.len);
            h = kh;
        }
        uint32_t new_meta = (it.len << 24) | aoff;
        uint32_t slot = (uint32_t)h & mask;
        for (;;) {
            uint32_t expected = 0;
            if (__atomic_load_n(&ht[slot].meta, __ATOMIC_RELAXED) == 0u &&
                __atomic_compare_exchange_n(&ht[slot].meta, &expected, new_meta, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                ht[slot].key_or_hash = kh;
                ht[slot].id = it.id;
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    return NULL;
}

typedef struct {
    BpeModel *m;
    uint32_t init_start, init_end;
} MergeInitJob;

static void *merge_init_worker(void *arg) {
    MergeInitJob *j = (MergeInitJob *)arg;
    memset(j->m->merge_ht + j->init_start, 0xff, (size_t)(j->init_end - j->init_start) * sizeof(MergeSlot));
    return NULL;
}

typedef struct {
    BpeModel *m;
    const RawMerge *items;
    uint32_t count;
} MergeInsertJob;

static void *merge_insert_worker(void *arg) {
    MergeInsertJob *j = (MergeInsertJob *)arg;
    MergeSlot *ht = j->m->merge_ht;
    uint32_t mask = j->m->merge_mask;
    for (uint32_t k = 0; k < j->count; k++) {
        RawMerge rm = j->items[k];
        uint64_t rm_val = ((uint64_t)rm.rank << 32) | (uint64_t)rm.merged;
        uint32_t slot = (uint32_t)hash_u64(rm.key) & mask;
        for (;;) {
            uint64_t cur_key = __atomic_load_n(&ht[slot].key, __ATOMIC_ACQUIRE);
            if (cur_key == UINT64_MAX) {
                if (__atomic_compare_exchange_n(&ht[slot].key, &cur_key, rm.key, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    cur_key = rm.key;
                }
            }
            if (cur_key == rm.key) {
                uint64_t cur_rm = __atomic_load_n(&ht[slot].rank_merged, __ATOMIC_RELAXED);
                while (rm_val < cur_rm) {
                    if (__atomic_compare_exchange_n(&ht[slot].rank_merged, &cur_rm, rm_val, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                        break;
                    }
                }
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    return NULL;
}

HALO_EXPORT void *bpe_load_json(
    const uint8_t *buf,
    size_t vocab_start, size_t vocab_end,
    size_t merges_start, size_t merges_end,
    int merges_is_array,
    const uint8_t *const *added_strs,
    const int32_t *added_lens,
    const int32_t *added_ids,
    int n_added,
    int ignore_merges,
    const uint8_t *ucp_s1,
    const uint8_t *ucp_s2,
    size_t ucp_s2_len,
    int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;

    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->ignore_merges = ignore_merges;
    init_gpt2_u2b(m->gpt2_u2b);
    for (int i = 0; i < 256; i++) m->byte_to_id[i] = UINT32_MAX;

    m->ucp_s1 = (uint8_t *)malloc(4352);
    m->ucp_s2 = (uint8_t *)malloc(ucp_s2_len);
    if (!m->ucp_s1 || !m->ucp_s2) { bpe_free(m); return NULL; }
    memcpy(m->ucp_s1, ucp_s1, 4352);
    memcpy(m->ucp_s2, ucp_s2, ucp_s2_len);
    for (uint32_t cp = 0; cp < 128; cp++) m->byte_cls[cp] = ucp_class_slow(cp, m->ucp_s1, m->ucp_s2);
    for (uint32_t cp = 128; cp < 256; cp++) m->byte_cls[cp] = 9;

    m->trie_cap = 2048;
    m->trie = (TrieNode *)malloc((size_t)m->trie_cap * sizeof(TrieNode));
    if (!m->trie) { bpe_free(m); return NULL; }
    memset(m->trie[0].next, -1, sizeof(m->trie[0].next));
    m->trie[0].tok_id = -1;
    m->trie_len = 1;

    uint32_t max_added_id = 0;
    for (int i = 0; i < n_added; i++) {
        if (added_ids[i] < 0) { bpe_free(m); return NULL; }
        if ((uint32_t)added_ids[i] > max_added_id) max_added_id = (uint32_t)added_ids[i];
    }
    uint8_t *added_bm = (uint8_t *)calloc((max_added_id >> 3) + 2, 1);
    if (!added_bm) { bpe_free(m); return NULL; }
    for (int i = 0; i < n_added; i++) {
        uint32_t aid = (uint32_t)added_ids[i];
        if ((added_bm[aid >> 3] >> (aid & 7)) & 1) {
            free(added_bm); bpe_free(m); return NULL;
        }
        added_bm[aid >> 3] |= (uint8_t)(1u << (aid & 7));
        if (trie_add(m, added_strs[i], added_lens[i], added_ids[i]) != 0) {
            free(added_bm); bpe_free(m); return NULL;
        }
    }
    for (int b = 0; b < 256; b++) {
        if (m->added_first[b]) {
            if (m->n_added_triggers < 4) m->added_triggers[m->n_added_triggers] = (uint8_t)b;
            m->n_added_triggers++;
        }
    }

    size_t vbytes = vocab_end - vocab_start;
    int vt = (vbytes < 65536) ? 1 : n_threads;
    VocabParseJob vjobs[16];
    pthread_t ths[16];
    size_t vcuts[17];
    vcuts[0] = vocab_start;
    vcuts[vt] = vocab_end;
    for (int t = 1; t < vt; t++) {
        size_t guess = vocab_start + (vbytes * (size_t)t) / (size_t)vt;
        vcuts[t] = snap_vocab_boundary(buf, guess, vocab_end);
        if (vcuts[t] < vcuts[t - 1]) vcuts[t] = vcuts[t - 1];
    }
    for (int t = 0; t < vt; t++) {
        memset(&vjobs[t], 0, sizeof(VocabParseJob));
        vjobs[t].buf = buf;
        vjobs[t].start = vcuts[t];
        vjobs[t].end = vcuts[t + 1];
        vjobs[t].added_id_bitmap = added_bm;
        vjobs[t].max_added_id = max_added_id;
        vjobs[t].u2b = m->gpt2_u2b;
    }
    if (vt == 1) {
        vocab_parse_worker(&vjobs[0]);
    } else {
        for (int t = 0; t < vt; t++) pthread_create(&ths[t], NULL, vocab_parse_worker, &vjobs[t]);
        for (int t = 0; t < vt; t++) pthread_join(ths[t], NULL);
    }
    free(added_bm);

    int verr = 0;
    size_t total_arena = 0;
    uint32_t total_items = 0;
    uint32_t max_vid = (n_added > 0) ? max_added_id : 0;
    for (int t = 0; t < vt; t++) {
        verr |= vjobs[t].err;
        total_arena += vjobs[t].arena_len;
        total_items += vjobs[t].n_items;
        if (vjobs[t].max_id > max_vid) max_vid = vjobs[t].max_id;
    }
    if (verr || total_items == 0 || total_arena > 0xffffffu ||
        (uint64_t)total_items + (uint64_t)n_added != (uint64_t)max_vid + 1ULL) {
        for (int t = 0; t < vt; t++) { free(vjobs[t].arena); free(vjobs[t].items); }
        bpe_free(m);
        return NULL;
    }
    m->vocab_size = total_items + (uint32_t)n_added;

    m->vocab_arena = (uint8_t *)malloc(total_arena + 16);
    uint32_t ht_sz = 1024;
    while (ht_sz < total_items * 2u) ht_sz <<= 1;
    m->vocab_ht = (VocabSlot *)calloc(ht_sz, sizeof(VocabSlot));
    if (!m->vocab_arena || !m->vocab_ht) {
        for (int t = 0; t < vt; t++) { free(vjobs[t].arena); free(vjobs[t].items); }
        bpe_free(m);
        return NULL;
    }
    m->vocab_mask = ht_sz - 1;
    size_t a_bases[16];
    size_t a_cur = 0;
    for (int t = 0; t < vt; t++) {
        a_bases[t] = a_cur;
        for (uint32_t k = 0; k < vjobs[t].n_items; k++) {
            if (vjobs[t].items[k].len > 8u) a_cur += vjobs[t].items[k].len;
        }
    }
    m->vocab_arena_len = a_cur;

    VocabInsertJob vijobs[16];
    for (int t = 0; t < vt; t++) {
        vijobs[t].m = m;
        vijobs[t].vj = &vjobs[t];
        vijobs[t].arena_base = a_bases[t];
    }
    if (vt == 1) {
        vocab_insert_worker(&vijobs[0]);
    } else {
        for (int t = 0; t < vt; t++) pthread_create(&ths[t], NULL, vocab_insert_worker, &vijobs[t]);
        for (int t = 0; t < vt; t++) pthread_join(ths[t], NULL);
    }
    for (int t = 0; t < vt; t++) {
        free(vjobs[t].arena);
        free(vjobs[t].items);
    }

    for (int b = 0; b < 256; b++) {
        if (m->byte_to_id[b] == UINT32_MAX) { bpe_free(m); return NULL; }
    }

    size_t mbytes = merges_end - merges_start;
    int mt = (mbytes < 65536) ? 1 : n_threads;
    MergeParseJob mjobs[16];
    size_t mcuts[17];
    mcuts[0] = merges_start;
    mcuts[mt] = merges_end;
    for (int t = 1; t < mt; t++) {
        size_t guess = merges_start + (mbytes * (size_t)t) / (size_t)mt;
        mcuts[t] = snap_merge_boundary(buf, guess, merges_end, merges_is_array);
        if (mcuts[t] < mcuts[t - 1]) mcuts[t] = mcuts[t - 1];
    }
    for (int t = 0; t < mt; t++) {
        memset(&mjobs[t], 0, sizeof(MergeParseJob));
        mjobs[t].m = m;
        mjobs[t].buf = buf;
        mjobs[t].start = mcuts[t];
        mjobs[t].end = mcuts[t + 1];
        mjobs[t].is_array_format = merges_is_array;
    }
    if (mt == 1) {
        merge_count_worker(&mjobs[0]);
    } else {
        for (int t = 0; t < mt; t++) pthread_create(&ths[t], NULL, merge_count_worker, &mjobs[t]);
        for (int t = 0; t < mt; t++) pthread_join(ths[t], NULL);
    }
    uint32_t total_merges = 0;
    for (int t = 0; t < mt; t++) {
        mjobs[t].rank_start = total_merges;
        total_merges += mjobs[t].count;
    }
    if (mt == 1) {
        merge_parse_worker(&mjobs[0]);
    } else {
        for (int t = 0; t < mt; t++) pthread_create(&ths[t], NULL, merge_parse_worker, &mjobs[t]);
        for (int t = 0; t < mt; t++) pthread_join(ths[t], NULL);
    }
    int merr = 0;
    for (int t = 0; t < mt; t++) merr |= mjobs[t].err;
    if (merr) {
        for (int t = 0; t < mt; t++) free(mjobs[t].out);
        bpe_free(m);
        return NULL;
    }

    uint32_t mht_sz = 1024;
    while (mht_sz < (uint32_t)((uint64_t)total_merges * 185ULL / 100ULL + 16ULL)) mht_sz <<= 1;
    m->merge_ht = (MergeSlot *)malloc(mht_sz * sizeof(MergeSlot));
    if (!m->merge_ht) {
        for (int t = 0; t < mt; t++) free(mjobs[t].out);
        bpe_free(m);
        return NULL;
    }
    m->merge_mask = mht_sz - 1;
    if (mt == 1) {
        memset(m->merge_ht, 0xff, (size_t)mht_sz * sizeof(MergeSlot));
        MergeInsertJob mij = {m, mjobs[0].out, mjobs[0].count};
        merge_insert_worker(&mij);
    } else {
        MergeInitJob init_jobs[16];
        for (int t = 0; t < mt; t++) {
            init_jobs[t].m = m;
            init_jobs[t].init_start = (uint32_t)(((uint64_t)mht_sz * (uint64_t)t) / (uint64_t)mt);
            init_jobs[t].init_end = (uint32_t)(((uint64_t)mht_sz * (uint64_t)(t + 1)) / (uint64_t)mt);
            pthread_create(&ths[t], NULL, merge_init_worker, &init_jobs[t]);
        }
        for (int t = 0; t < mt; t++) pthread_join(ths[t], NULL);

        MergeInsertJob mijobs[16];
        for (int t = 0; t < mt; t++) {
            mijobs[t].m = m;
            mijobs[t].items = mjobs[t].out;
            mijobs[t].count = mjobs[t].count;
            pthread_create(&ths[t], NULL, merge_insert_worker, &mijobs[t]);
        }
        for (int t = 0; t < mt; t++) pthread_join(ths[t], NULL);
    }
    for (int t = 0; t < mt; t++) free(mjobs[t].out);
    return (void *)m;
}

HALO_EXPORT uint32_t bpe_vocab_size(const void *handle) {
    return ((const BpeModel *)handle)->vocab_size;
}

HALO_EXPORT uint32_t bpe_lookup_vocab(const void *handle, const uint8_t *bytes, uint32_t len) {
    return vocab_lookup_any((const BpeModel *)handle, bytes, len);
}
"""

# -------------------- TU 2A: Single-Pass 64-Byte SIMD Bitmask Pretokenizer + L1 Fast Hit (-O2, ~230 lines) --------------------

_C_BPE_TOK_HOT_SOURCE = r"""
#include "bpe_common.h"

#if defined(__GNUC__) || defined(__clang__)
#define HALO_NOINLINE __attribute__((noinline))
#else
#define HALO_NOINLINE
#endif

#if defined(__AVX2__)
typedef char v32i8 __attribute__((vector_size(32)));
typedef uint8_t v32u8 __attribute__((vector_size(32)));

static inline const uint8_t *find_either_byte(const uint8_t *s, size_t len, uint8_t t0, uint8_t t1) {
    v32u8 vt0 = (v32u8){
        t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,
        t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0
    };
    v32u8 vt1 = (v32u8){
        t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,
        t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1
    };
    size_t i = 0;
    while (i + 32u <= len) {
        v32u8 v;
        memcpy(&v, s + i, 32);
        uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256((v32i8)((v == vt0) | (v == vt1)));
        if (mask != 0u) return s + i + (size_t)__builtin_ctz(mask);
        i += 32u;
    }
    while (i < len) {
        if (s[i] == t0 || s[i] == t1) return s + i;
        i++;
    }
    return NULL;
}

static inline void classify_64b(
    const uint8_t *p, uint8_t t0, uint8_t t1, int check_trig,
    uint64_t *m_lower, uint64_t *m_upper, uint64_t *m_nonascii, uint64_t *m_trig
) {
    const v32u8 va = (v32u8){
        'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a',
        'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'
    };
    const v32u8 vA = (v32u8){
        'A','A','A','A','A','A','A','A','A','A','A','A','A','A','A','A',
        'A','A','A','A','A','A','A','A','A','A','A','A','A','A','A','A'
    };
    const v32u8 v26 = (v32u8){
        26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,
        26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26
    };
    v32u8 lo, hi;
    memcpy(&lo, p, 32);
    memcpy(&hi, p + 32, 32);
    *m_lower = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((v32u8)(lo - va) < v26))
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((v32u8)(hi - va) < v26)) << 32);
    *m_upper = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((v32u8)(lo - vA) < v26))
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((v32u8)(hi - vA) < v26)) << 32);
    *m_nonascii = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)lo)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)hi) << 32);
    if (check_trig) {
        v32u8 vt0 = (v32u8){
            t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,
            t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0
        };
        v32u8 vt1 = (v32u8){
            t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,
            t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1
        };
        *m_trig = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((lo == vt0) | (lo == vt1)))
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256((v32i8)((hi == vt0) | (hi == vt1))) << 32);
    } else {
        *m_trig = 0ULL;
    }
}
#elif defined(__SSE2__)
typedef char v16i8 __attribute__((vector_size(16)));
typedef uint8_t v16u8 __attribute__((vector_size(16)));

static inline const uint8_t *find_either_byte(const uint8_t *s, size_t len, uint8_t t0, uint8_t t1) {
    v16u8 vt0 = (v16u8){t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0};
    v16u8 vt1 = (v16u8){t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1};
    size_t i = 0;
    while (i + 16u <= len) {
        v16u8 v;
        memcpy(&v, s + i, 16);
        uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v == vt0) | (v == vt1)));
        if (mask != 0u) return s + i + (size_t)__builtin_ctz(mask);
        i += 16u;
    }
    while (i < len) {
        if (s[i] == t0 || s[i] == t1) return s + i;
        i++;
    }
    return NULL;
}

static inline void classify_64b(
    const uint8_t *p, uint8_t t0, uint8_t t1, int check_trig,
    uint64_t *m_lower, uint64_t *m_upper, uint64_t *m_nonascii, uint64_t *m_trig
) {
    const v16u8 va = (v16u8){'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const v16u8 vA = (v16u8){'A','A','A','A','A','A','A','A','A','A','A','A','A','A','A','A'};
    const v16u8 v26 = (v16u8){26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    v16u8 v0, v1, v2, v3;
    memcpy(&v0, p, 16); memcpy(&v1, p + 16, 16); memcpy(&v2, p + 32, 16); memcpy(&v3, p + 48, 16);
    *m_lower = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v0 - va) < v26))
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v1 - va) < v26)) << 16)
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v2 - va) < v26)) << 32)
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v3 - va) < v26)) << 48);
    *m_upper = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v0 - vA) < v26))
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v1 - vA) < v26)) << 16)
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v2 - vA) < v26)) << 32)
             | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v16u8)(v3 - vA) < v26)) << 48);
    *m_nonascii = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)v0)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)v1) << 16)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)v2) << 32)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)v3) << 48);
    if (check_trig) {
        v16u8 vt0 = (v16u8){t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0,t0};
        v16u8 vt1 = (v16u8){t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1,t1};
        *m_trig = (uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v0 == vt0) | (v0 == vt1)))
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v1 == vt0) | (v1 == vt1))) << 16)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v2 == vt0) | (v2 == vt1))) << 32)
                | ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb128((v16i8)((v3 == vt0) | (v3 == vt1))) << 48);
    } else {
        *m_trig = 0ULL;
    }
}
#elif defined(__ARM_NEON)
#include <arm_neon.h>

static inline const uint8_t *find_either_byte(const uint8_t *s, size_t len, uint8_t t0, uint8_t t1) {
    uint8x16_t vt0 = vdupq_n_u8(t0);
    uint8x16_t vt1 = vdupq_n_u8(t1);
    size_t i = 0;
    while (i + 16u <= len) {
        uint8x16_t v = vld1q_u8(s + i);
        uint8x16_t eq = vorrq_u8(vceqq_u8(v, vt0), vceqq_u8(v, vt1));
        uint8x8_t n = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(n), 0);
        if (bits != 0ULL) return s + i + (size_t)(__builtin_ctzll(bits) >> 2);
        i += 16u;
    }
    while (i < len) {
        if (s[i] == t0 || s[i] == t1) return s + i;
        i++;
    }
    return NULL;
}

static inline uint64_t neon_mask64(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
    static const uint8_t BITM[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    uint8x16_t bm = vld1q_u8(BITM);
    uint8x16_t t0 = vpaddq_u8(vandq_u8(a, bm), vandq_u8(b, bm));
    uint8x16_t t1 = vpaddq_u8(vandq_u8(c, bm), vandq_u8(d, bm));
    uint8x16_t s0 = vpaddq_u8(t0, t1);
    uint8x16_t s1 = vpaddq_u8(s0, s0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(s1), 0);
}

static inline void classify_64b(
    const uint8_t *p, uint8_t t0, uint8_t t1, int check_trig,
    uint64_t *m_lower, uint64_t *m_upper, uint64_t *m_nonascii, uint64_t *m_trig
) {
    uint8x16_t v0 = vld1q_u8(p);
    uint8x16_t v1 = vld1q_u8(p + 16);
    uint8x16_t v2 = vld1q_u8(p + 32);
    uint8x16_t v3 = vld1q_u8(p + 48);
    uint8x16_t va = vdupq_n_u8((uint8_t)'a');
    uint8x16_t vA = vdupq_n_u8((uint8_t)'A');
    uint8x16_t v26 = vdupq_n_u8(26u);
    uint8x16_t v80 = vdupq_n_u8(0x80u);
    *m_lower = neon_mask64(
        vcltq_u8(vsubq_u8(v0, va), v26), vcltq_u8(vsubq_u8(v1, va), v26),
        vcltq_u8(vsubq_u8(v2, va), v26), vcltq_u8(vsubq_u8(v3, va), v26)
    );
    *m_upper = neon_mask64(
        vcltq_u8(vsubq_u8(v0, vA), v26), vcltq_u8(vsubq_u8(v1, vA), v26),
        vcltq_u8(vsubq_u8(v2, vA), v26), vcltq_u8(vsubq_u8(v3, vA), v26)
    );
    *m_nonascii = neon_mask64(
        vcgeq_u8(v0, v80), vcgeq_u8(v1, v80), vcgeq_u8(v2, v80), vcgeq_u8(v3, v80)
    );
    if (check_trig) {
        uint8x16_t vt0 = vdupq_n_u8(t0);
        uint8x16_t vt1 = vdupq_n_u8(t1);
        *m_trig = neon_mask64(
            vorrq_u8(vceqq_u8(v0, vt0), vceqq_u8(v0, vt1)),
            vorrq_u8(vceqq_u8(v1, vt0), vceqq_u8(v1, vt1)),
            vorrq_u8(vceqq_u8(v2, vt0), vceqq_u8(v2, vt1)),
            vorrq_u8(vceqq_u8(v3, vt0), vceqq_u8(v3, vt1))
        );
    } else {
        *m_trig = 0ULL;
    }
}
#else
static inline const uint8_t *find_either_byte(const uint8_t *s, size_t len, uint8_t t0, uint8_t t1) {
    const uint8_t *p0 = (const uint8_t *)memchr(s, t0, len);
    const uint8_t *p1 = (t1 != t0) ? (const uint8_t *)memchr(s, t1, len) : NULL;
    if (!p0) return p1;
    if (!p1) return p0;
    return (p0 < p1) ? p0 : p1;
}

static inline void classify_64b(
    const uint8_t *p, uint8_t t0, uint8_t t1, int check_trig,
    uint64_t *m_lower, uint64_t *m_upper, uint64_t *m_nonascii, uint64_t *m_trig
) {
    uint64_t ml = 0, mu = 0, mn = 0, mt = 0;
    for (unsigned i = 0; i < 64u; i++) {
        uint8_t b = p[i];
        uint64_t bit = 1ULL << i;
        if ((uint8_t)(b - (uint8_t)'a') < 26u) ml |= bit;
        if ((uint8_t)(b - (uint8_t)'A') < 26u) mu |= bit;
        if (b >= 0x80u) mn |= bit;
        if (check_trig && (b == t0 || b == t1)) mt |= bit;
    }
    *m_lower = ml; *m_upper = mu; *m_nonascii = mn; *m_trig = mt;
}
#endif

static inline int is_ws_ascii(uint8_t c) { return c == 1 || c == 2 || c == 3; }

static inline unsigned scan_mask_from(uint64_t mask, unsigned o2) {
    if (o2 >= 64u) return 64u;
    uint64_t inv = ~(mask >> o2);
    unsigned step = inv ? (unsigned)__builtin_ctzll(inv) : (64u - o2);
    unsigned e = o2 + step;
    return (e < 64u) ? e : 64u;
}

static inline int trie_match_at(const BpeModel *m, const uint8_t *s, size_t len, size_t p, size_t *out_end) {
    int cur = 0, best_id = -1;
    size_t best_end = p, q = p;
    while (q < len) {
        int nxt = m->trie[cur].next[s[q]];
        if (nxt < 0) break;
        cur = nxt;
        q++;
        if (m->trie[cur].tok_id >= 0) {
            best_id = m->trie[cur].tok_id;
            best_end = q;
        }
    }
    *out_end = best_end;
    return best_id;
}

static HALO_NOINLINE void bpe_encode_doc_64b(
    const BpeModel *m, const uint8_t *s, size_t len, const uint8_t *buf_end,
    BpeCache *bc, TokBuf *out, size_t stop_at, uint8_t t0, uint8_t t1, int check_trig
) {
    const uint8_t *bc_tbl = m->byte_cls;
    size_t eff_stop = stop_at ? stop_at : (size_t)-1;
    size_t pos = 0;
    while (pos < len && out->len < eff_stop) {
        if (len - pos < 64u) {
            if (!check_trig) {
                bpe_encode_span_no_added(m, s + pos, len - pos, buf_end, bc, out, stop_at);
                return;
            }
            const uint8_t *tail = s + pos;
            size_t tlen = len - pos;
            const uint8_t *hit = find_either_byte(tail, tlen, t0, t1);
            if (!hit) {
                bpe_encode_span_no_added(m, tail, tlen, buf_end, bc, out, stop_at);
                return;
            }
            size_t seg_start = 0;
            while (hit) {
                if (out->len >= eff_stop) return;
                size_t p = (size_t)(hit - tail);
                size_t best_end = p;
                int best_id = trie_match_at(m, tail, tlen, p, &best_end);
                size_t resume;
                if (best_id >= 0) {
                    if (p > seg_start) {
                        bpe_encode_span_no_added(m, tail + seg_start, p - seg_start, buf_end, bc, out, stop_at);
                        if (out->len >= eff_stop) return;
                    }
                    out->data[out->len++] = (uint32_t)best_id;
                    seg_start = best_end;
                    resume = best_end;
                } else {
                    resume = p + 1;
                }
                hit = (resume < tlen) ? find_either_byte(tail + resume, tlen - resume, t0, t1) : NULL;
            }
            if (tlen > seg_start && out->len < eff_stop) {
                bpe_encode_span_no_added(m, tail + seg_start, tlen - seg_start, buf_end, bc, out, stop_at);
            }
            return;
        }

        uint64_t m_lower, m_upper, m_nonascii, m_trig;
        const uint8_t *bp = s + pos;
        classify_64b(bp, t0, t1, check_trig, &m_lower, &m_upper, &m_nonascii, &m_trig);

        if (m_trig) {
            int found_id = -1;
            size_t found_end = 0;
            unsigned found_off = 64u;
            uint64_t tm = m_trig;
            while (tm) {
                unsigned off = (unsigned)__builtin_ctzll(tm);
                tm &= tm - 1ULL;
                size_t bend = 0;
                int bid = trie_match_at(m, s, len, pos + off, &bend);
                if (bid >= 0) {
                    found_id = bid;
                    found_end = bend;
                    found_off = off;
                    break;
                }
            }
            if (found_id >= 0) {
                if (found_off > 0u) {
                    bpe_encode_span_no_added(m, bp, found_off, buf_end, bc, out, stop_at);
                    if (out->len >= eff_stop) return;
                }
                out->data[out->len++] = (uint32_t)found_id;
                pos = found_end;
                continue;
            }
        }

        unsigned o = 0;
        while (o < 64u && out->len < eff_stop) {
            uint8_t b0 = bp[o];
            unsigned e = 64u;
            if (b0 == (uint8_t)' ') {
                if (o + 1u >= 64u) break;
                if ((m_lower >> (o + 1u)) & 1ULL) {
                    e = scan_mask_from(m_lower, o + 2u);
                    if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                } else if ((m_upper >> (o + 1u)) & 1ULL) {
                    e = scan_mask_from(m_lower, scan_mask_from(m_upper, o + 2u));
                    if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                } else {
                    uint8_t c1 = bc_tbl[bp[o + 1u]];
                    if (c1 == 8) {
                        out->data[out->len++] = m->byte_to_id[(uint8_t)' '];
                        o += 1u;
                        continue;
                    } else if (c1 == 0) {
                        e = o + 2u;
                        while (e < 64u && bc_tbl[bp[e]] == 0) e++;
                        if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                        while (e < 64u && (bp[e] == '\r' || bp[e] == '\n' || bp[e] == '/')) e++;
                        if (e >= 64u) break;
                    } else {
                        break;
                    }
                }
            } else if ((m_lower >> o) & 1ULL) {
                e = scan_mask_from(m_lower, o + 1u);
                if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
            } else if ((m_upper >> o) & 1ULL) {
                e = scan_mask_from(m_lower, scan_mask_from(m_upper, o + 1u));
                if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
            } else {
                uint8_t c0 = bc_tbl[b0];
                if (c0 == 0) {
                    if (o + 1u >= 64u) break;
                    uint8_t c1 = bc_tbl[bp[o + 1u]];
                    if (c1 == 2 || c1 == 3 || c1 == 8) {
                        out->data[out->len++] = m->byte_to_id[b0];
                        o += 1u;
                        continue;
                    } else if (c1 == 5) {
                        e = scan_mask_from(m_lower, o + 2u);
                        if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                    } else if (c1 == 0) {
                        e = o + 2u;
                        while (e < 64u && bc_tbl[bp[e]] == 0) e++;
                        if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                        while (e < 64u && (bp[e] == '\r' || bp[e] == '\n' || bp[e] == '/')) e++;
                        if (e >= 64u) break;
                    } else if (c1 == 1) {
                        e = o + 1u;
                        while (e < 64u && (bp[e] == '\r' || bp[e] == '\n' || bp[e] == '/')) e++;
                        if (e >= 64u) break;
                    } else if (c1 == 4) {
                        e = scan_mask_from(m_lower, scan_mask_from(m_upper, o + 2u));
                        if (e >= 64u || ((m_nonascii >> e) & 1ULL)) break;
                    } else {
                        break;
                    }
                } else if (c0 == 8) {
                    out->data[out->len++] = m->byte_to_id[b0];
                    o += 1u;
                    continue;
                } else if (c0 == 1) {
                    e = o + 1u;
                    while (e < 64u && (bp[e] == '\n' || bp[e] == '\r')) e++;
                    if (e >= 64u || ((m_nonascii >> e) & 1ULL) || is_ws_ascii(bc_tbl[bp[e]])) break;
                } else {
                    break;
                }
            }
            bpe_encode_piece_fast(m, bp + o, (size_t)(e - o), buf_end, bc, out);
            o = e;
        }

        if (o > 0u) {
            pos += o;
            continue;
        }

        /* Rare o == 0 fallback: non-ASCII, multi-space, or >=64B piece at pos (no added token in [pos..pos+64)). */
        size_t span_end = len;
        size_t nxt = tekken_next_piece_slow(m, s, len, pos);
        if (check_trig && nxt >= pos + 63u) {
            const uint8_t *hit = find_either_byte(s + pos + 64u, len - (pos + 64u), t0, t1);
            while (hit) {
                size_t p = (size_t)(hit - s);
                size_t bend = 0;
                if (trie_match_at(m, s, len, p, &bend) >= 0) {
                    span_end = p;
                    break;
                }
                hit = (p + 1u < len) ? find_either_byte(s + p + 1u, len - (p + 1u), t0, t1) : NULL;
            }
            if (span_end < len) {
                nxt = tekken_next_piece_slow(m, s, span_end, pos);
            }
        }
        bpe_encode_piece_fast(m, s + pos, nxt - pos, buf_end, bc, out);
        pos = nxt;
    }
}

void bpe_encode_doc(
    const BpeModel *m, const uint8_t *s, size_t len, const uint8_t *buf_end,
    BpeCache *bc, TokBuf *out, size_t stop_at
) {
    if (!tb_ensure(out, len)) return;
    if (m->n_added_triggers == 0) {
        bpe_encode_doc_64b(m, s, len, buf_end, bc, out, stop_at, 0, 0, 0);
        return;
    }
    if (m->n_added_triggers <= 2) {
        uint8_t t0 = m->added_triggers[0];
        uint8_t t1 = (m->n_added_triggers == 2) ? m->added_triggers[1] : t0;
        bpe_encode_doc_64b(m, s, len, buf_end, bc, out, stop_at, t0, t1, 1);
        return;
    }
    size_t eff_stop = stop_at ? stop_at : (size_t)-1;
    size_t seg_start = 0, p = 0;
    while (p < len) {
        if (out->len >= eff_stop) return;
        if (m->added_first[s[p]]) {
            size_t best_end = p;
            int best_id = trie_match_at(m, s, len, p, &best_end);
            if (best_id >= 0) {
                if (p > seg_start) {
                    bpe_encode_span_no_added(m, s + seg_start, p - seg_start, buf_end, bc, out, stop_at);
                    if (out->len >= eff_stop) return;
                }
                out->data[out->len++] = (uint32_t)best_id;
                p = best_end;
                seg_start = best_end;
                continue;
            }
        }
        p++;
    }
    if (len > seg_start && out->len < eff_stop) {
        bpe_encode_span_no_added(m, s + seg_start, len - seg_start, buf_end, bc, out, stop_at);
    }
}
"""

# -------------------- TU 2B: L1-Miss Vocab/BPE + Short-Span Tail Scanner (-O2, ~170 lines, parallel compile) --------------------

_C_BPE_MISS_SOURCE = r"""
#include "bpe_common.h"

static inline int is_ws_ascii(uint8_t c) { return c == 1 || c == 2 || c == 3; }

static inline size_t scan_ascii_range_tail(const uint8_t *s, size_t len, size_t e, uint8_t base) {
    while (e < len && (uint8_t)(s[e] - base) < 26u) e++;
    return e;
}

static inline size_t tekken_next_piece_tail(const BpeModel *m, const uint8_t *s, size_t len, size_t pos) {
    const uint8_t *bc = m->byte_cls;
    uint8_t c0 = bc[s[pos]];
    if (c0 == 2 && pos + 1 < len) {
        uint8_t c1 = bc[s[pos + 1]];
        if (c1 == 5) {
            size_t e = scan_ascii_range_tail(s, len, pos + 2, (uint8_t)'a');
            if (e == len || s[e] < 0x80u) return e;
        } else if (c1 == 4) {
            size_t e = scan_ascii_range_tail(s, len, pos + 2, (uint8_t)'A');
            e = scan_ascii_range_tail(s, len, e, (uint8_t)'a');
            if (e == len || s[e] < 0x80u) return e;
        } else if (c1 == 0) {
            size_t e = pos + 2;
            while (e < len && bc[s[e]] == 0) e++;
            if (e == len || s[e] < 0x80u) {
                while (e < len && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) e++;
                return e;
            }
        } else if (c1 == 8) {
            return pos + 1;
        }
    } else if (c0 == 5) {
        size_t e = scan_ascii_range_tail(s, len, pos + 1, (uint8_t)'a');
        if (e == len || s[e] < 0x80u) return e;
    } else if (c0 == 0) {
        if (pos + 1 == len) return pos + 1;
        uint8_t c1 = bc[s[pos + 1]];
        if (c1 == 2 || c1 == 3 || c1 == 8) return pos + 1;
        if (c1 == 5) {
            size_t e = scan_ascii_range_tail(s, len, pos + 2, (uint8_t)'a');
            if (e == len || s[e] < 0x80u) return e;
        } else if (c1 == 0) {
            size_t e = pos + 2;
            while (e < len && bc[s[e]] == 0) e++;
            if (e == len || s[e] < 0x80u) {
                while (e < len && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) e++;
                return e;
            }
        } else if (c1 == 1) {
            size_t e = pos + 1;
            while (e < len && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) e++;
            return e;
        } else if (c1 == 4) {
            size_t e = scan_ascii_range_tail(s, len, pos + 2, (uint8_t)'A');
            e = scan_ascii_range_tail(s, len, e, (uint8_t)'a');
            if (e == len || s[e] < 0x80u) return e;
        }
    } else if (c0 == 8) {
        return pos + 1;
    } else if (c0 == 4) {
        size_t e = scan_ascii_range_tail(s, len, pos + 1, (uint8_t)'A');
        e = scan_ascii_range_tail(s, len, e, (uint8_t)'a');
        if (e == len || s[e] < 0x80u) return e;
    } else if (c0 == 1) {
        size_t e = pos + 1;
        while (e < len && (s[e] == '\n' || s[e] == '\r')) e++;
        if (e == len || (s[e] < 0x80u && !is_ws_ascii(bc[s[e]]))) return e;
    }
    return tekken_next_piece_slow(m, s, len, pos);
}

void bpe_encode_piece_miss(
    const BpeModel *m, const uint8_t *p, size_t len, uint64_t kh, uint64_t prod, uint32_t l1_idx,
    BpeCache *bc, TokBuf *out
) {
    uint32_t cs = 0;
    int can_cache = (len <= 32u);
    if (len <= 8u) {
        uint64_t h = prod ^ (prod >> 32);
        if (m->ignore_merges) {
            uint32_t vid = vocab_lookup_le8_hashed(m, kh, (uint32_t)len, h);
            if (vid != UINT32_MAX) {
                bc->l1[l1_idx] = (L1Slot){kh, vid, (uint32_t)len << 28};
                out->data[out->len++] = vid;
                return;
            }
        }
        cs = (uint32_t)h & BC_MASK;
        BpeCacheSlot *sl = &bc->slots[cs];
        if ((sl->meta >> 26) == len && sl->kh == kh) {
            uint32_t tl = (sl->meta >> 20) & 63u;
            memcpy(out->data + out->len, bc->tok_a + sl->tok_off, (size_t)tl * sizeof(uint32_t));
            out->len += tl;
            return;
        }
    } else if (len <= 16u) {
        uint64_t lo, hi;
        memcpy(&lo, p, 8);
        memcpy(&hi, p + len - 8u, 8);
        uint64_t h2 = ((lo ^ ((uint64_t)len << 56)) * 0x9e3779b97f4a7c15ULL) ^ (hi * 0xbf58476d1ce4e5b9ULL);
        uint32_t l2_idx = (uint32_t)(h2 >> (64u - L2G_BITS));
        L2Gt8Slot *l2s = &bc->l2g[l2_idx];
        uint32_t lt1 = l2s->len_tok1;
        if (l2s->lo == lo && l2s->hi == hi && (lt1 >> 28) == (uint32_t)(len - 8u)) {
            out->data[out->len] = l2s->tok0;
            out->data[out->len + 1] = lt1 & L1_TOK1_MASK;
            out->len += 1u + ((lt1 >> 27) & 1u);
            return;
        }
        kh = hash_bytes(p, (uint32_t)len);
        if (m->ignore_merges) {
            uint32_t vid = vocab_lookup_gt8(m, p, (uint32_t)len, kh);
            if (vid != UINT32_MAX) {
                l2s->lo = lo;
                l2s->hi = hi;
                l2s->tok0 = vid;
                l2s->len_tok1 = (uint32_t)(len - 8u) << 28;
                out->data[out->len++] = vid;
                return;
            }
        }
        cs = (uint32_t)kh & BC_MASK;
        BpeCacheSlot *sl = &bc->slots[cs];
        if ((sl->meta >> 26) == len && sl->kh == kh &&
            memcmp(bc->str_a + (sl->meta & 0xfffffu), p, len) == 0) {
            uint32_t tl = (sl->meta >> 20) & 63u;
            memcpy(out->data + out->len, bc->tok_a + sl->tok_off, (size_t)tl * sizeof(uint32_t));
            out->len += tl;
            return;
        }
    } else if (len <= 32u) {
        kh = hash_bytes(p, (uint32_t)len);
        if (m->ignore_merges) {
            uint32_t vid = vocab_lookup_gt8(m, p, (uint32_t)len, kh);
            if (vid != UINT32_MAX) {
                out->data[out->len++] = vid;
                return;
            }
        }
        cs = (uint32_t)kh & BC_MASK;
        BpeCacheSlot *sl = &bc->slots[cs];
        if ((sl->meta >> 26) == len && sl->kh == kh &&
            memcmp(bc->str_a + (sl->meta & 0xfffffu), p, len) == 0) {
            uint32_t tl = (sl->meta >> 20) & 63u;
            memcpy(out->data + out->len, bc->tok_a + sl->tok_off, (size_t)tl * sizeof(uint32_t));
            out->len += tl;
            return;
        }
    } else if (len <= 255u) {
        kh = hash_bytes(p, (uint32_t)len);
        if (m->ignore_merges) {
            uint32_t vid = vocab_lookup_gt8(m, p, (uint32_t)len, kh);
            if (vid != UINT32_MAX) {
                out->data[out->len++] = vid;
                return;
            }
        }
    }

    if (len > 256u) {
        bpe_encode_long_piece(m, p, len, out);
        return;
    }

    uint32_t ids[256], prk[256], pmg[256];
    size_t n = len;
    for (size_t i = 0; i < n; i++) ids[i] = m->byte_to_id[p[i]];
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t rk, mg;
        if (merge_lookup(m, ids[i], ids[i + 1], &rk, &mg)) { prk[i] = rk; pmg[i] = mg; }
        else { prk[i] = UINT32_MAX; pmg[i] = 0; }
    }
    while (n > 1) {
        uint32_t br = UINT32_MAX;
        size_t bp = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            if (prk[i] < br) { br = prk[i]; bp = i; }
        }
        if (br == UINT32_MAX) break;
        uint32_t pa = ids[bp], pb = ids[bp + 1], mg = pmg[bp];
        size_t w = bp, i = bp;
        while (i < n) {
            if (i + 1 < n && ids[i] == pa && ids[i + 1] == pb) {
                ids[w] = mg;
                prk[w] = UINT32_MAX - 1u;
                if (w > 0) prk[w - 1] = UINT32_MAX - 1u;
                w++;
                i += 2;
            } else {
                ids[w] = ids[i];
                prk[w] = prk[i];
                pmg[w] = pmg[i];
                w++;
                i++;
            }
        }
        n = w;
        for (size_t k = (bp > 0 ? bp - 1 : 0); k + 1 < n; k++) {
            if (prk[k] == UINT32_MAX - 1u) {
                uint32_t rk2, mg2;
                if (merge_lookup(m, ids[k], ids[k + 1], &rk2, &mg2)) { prk[k] = rk2; pmg[k] = mg2; }
                else { prk[k] = UINT32_MAX; pmg[k] = 0; }
            }
        }
    }
    memcpy(out->data + out->len, ids, n * sizeof(uint32_t));
    out->len += n;
    if (len <= 8u) {
        if (n == 1u) {
            bc->l1[l1_idx] = (L1Slot){kh, ids[0], (uint32_t)len << 28};
            return;
        }
        if (n == 2u && ids[1] <= L1_TOK1_MASK) {
            bc->l1[l1_idx] = (L1Slot){kh, ids[0], ((uint32_t)len << 28) | L1_TOK1_BIT | ids[1]};
            return;
        }
    } else if (len <= 16u && (n == 1u || (n == 2u && ids[1] <= L1_TOK1_MASK))) {
        uint64_t lo, hi;
        memcpy(&lo, p, 8);
        memcpy(&hi, p + len - 8u, 8);
        uint64_t h2 = ((lo ^ ((uint64_t)len << 56)) * 0x9e3779b97f4a7c15ULL) ^ (hi * 0xbf58476d1ce4e5b9ULL);
        uint32_t l2_idx = (uint32_t)(h2 >> (64u - L2G_BITS));
        L2Gt8Slot *l2s = &bc->l2g[l2_idx];
        l2s->lo = lo;
        l2s->hi = hi;
        l2s->tok0 = ids[0];
        l2s->len_tok1 = ((uint32_t)(len - 8u) << 28) | ((n == 2u) ? (L1_TOK1_BIT | ids[1]) : 0u);
        return;
    }
    if (can_cache && n > 0 && n < 64u && bc->tlen + n <= BC_TOK_CAP &&
        (len <= 8u || bc->slen + len <= BC_STR_CAP)) {
        uint32_t soff = 0;
        if (len > 8u) {
            soff = (uint32_t)bc->slen;
            memcpy(bc->str_a + soff, p, len);
            bc->slen += len;
        }
        uint32_t toff = (uint32_t)bc->tlen;
        memcpy(bc->tok_a + toff, ids, n * sizeof(uint32_t));
        bc->tlen += n;
        bc->slots[cs] = (BpeCacheSlot){kh, toff, ((uint32_t)len << 26) | ((uint32_t)n << 20) | soff};
    }
}

void bpe_encode_span_no_added(
    const BpeModel *m, const uint8_t *s, size_t len, const uint8_t *buf_end,
    BpeCache *bc, TokBuf *out, size_t stop_at
) {
    size_t eff_stop = stop_at ? stop_at : (size_t)-1;
    size_t pos = 0;
    while (pos < len && out->len < eff_stop) {
        size_t nxt = tekken_next_piece_tail(m, s, len, pos);
        bpe_encode_piece_fast(m, s + pos, nxt - pos, buf_end, bc, out);
        pos = nxt;
    }
}
"""

# -------------------- TU 3: Cold Unicode Fallback + Heap BPE + Chunked Pool (-O1) --------------------

_C_BPE_TOK_COLD_SOURCE = r"""
#include "bpe_common.h"

static inline uint8_t next_cp_cls(const BpeModel *m, const uint8_t *s, size_t len, size_t pos, size_t *step) {
    uint8_t c0 = s[pos];
    if (c0 < 0x80u) { *step = 1; return m->byte_cls[c0]; }
    return ucp_class_slow(decode_utf8(s + pos, len - pos, step), m->ucp_s1, m->ucp_s2);
}

static inline int is_L(uint8_t c) { return c == 4 || c == 5 || c == 6; }
static inline int is_U(uint8_t c) { return c == 4 || c == 6 || c == 7; }
static inline int is_Low(uint8_t c) { return c == 5 || c == 6 || c == 7; }
static inline int is_WS(uint8_t c) { return c == 1 || c == 2 || c == 3; }
static inline int is_P0(uint8_t c) { return c != 1 && !is_L(c) && c != 8; }
static inline int is_P4(uint8_t c) { return !is_WS(c) && !is_L(c) && c != 8; }

size_t tekken_next_piece_slow(const BpeModel *m, const uint8_t *s, size_t len, size_t pos) {
    size_t st0 = 0;
    uint8_t c0 = next_cp_cls(m, s, len, pos, &st0);

    for (int try_p0 = is_P0(c0) ? 1 : 0; try_p0 >= 0; try_p0--) {
        size_t q = try_p0 ? (pos + st0) : pos;
        if (q >= len) continue;
        size_t st = 0;
        uint8_t c = next_cp_cls(m, s, len, q, &st);
        if (!is_U(c) && !is_Low(c)) continue;
        size_t u_end = q, last_u_low = 0;
        while (u_end < len) {
            size_t ust = 0;
            uint8_t uc = next_cp_cls(m, s, len, u_end, &ust);
            if (!is_U(uc)) break;
            u_end += ust;
            if (is_Low(uc)) last_u_low = u_end;
        }
        size_t low_end = u_end;
        while (low_end < len) {
            size_t lst = 0;
            uint8_t lc = next_cp_cls(m, s, len, low_end, &lst);
            if (!is_Low(lc)) break;
            low_end += lst;
        }
        if (low_end > u_end) return low_end;
        if (last_u_low > 0) return last_u_low;
    }

    for (int try_p0 = is_P0(c0) ? 1 : 0; try_p0 >= 0; try_p0--) {
        size_t q = try_p0 ? (pos + st0) : pos;
        if (q >= len) continue;
        size_t u_end = q;
        while (u_end < len) {
            size_t ust = 0;
            uint8_t uc = next_cp_cls(m, s, len, u_end, &ust);
            if (!is_U(uc)) break;
            u_end += ust;
        }
        if (u_end > q) {
            size_t low_end = u_end;
            while (low_end < len) {
                size_t lst = 0;
                uint8_t lc = next_cp_cls(m, s, len, low_end, &lst);
                if (!is_Low(lc)) break;
                low_end += lst;
            }
            return low_end;
        }
    }

    if (c0 == 8) return pos + st0;

    {
        size_t q = (c0 == 2) ? (pos + 1) : pos;
        if (q < len) {
            size_t st = 0;
            uint8_t c = next_cp_cls(m, s, len, q, &st);
            if (is_P4(c)) {
                size_t e = q + st;
                while (e < len) {
                    size_t est = 0;
                    uint8_t ec = next_cp_cls(m, s, len, e, &est);
                    if (!is_P4(ec)) break;
                    e += est;
                }
                while (e < len && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) e++;
                return e;
            }
        }
    }

    if (is_WS(c0)) {
        size_t ws_end = pos + st0;
        size_t last_crlf = (c0 == 1) ? ws_end : 0;
        size_t prev_ws = pos;
        while (ws_end < len) {
            size_t wst = 0;
            uint8_t wc = next_cp_cls(m, s, len, ws_end, &wst);
            if (!is_WS(wc)) break;
            prev_ws = ws_end;
            ws_end += wst;
            if (wc == 1) last_crlf = ws_end;
        }
        if (last_crlf > 0) return last_crlf;
        if (ws_end == len) return ws_end;
        if (prev_ws > pos) return prev_ws;
        return ws_end;
    }

    return pos + st0;
}

BpeCache *bpe_bc_alloc(void) {
    BpeCache *bc = (BpeCache *)calloc(1, sizeof(BpeCache));
    if (!bc) return NULL;
    bc->l1_raw = calloc(1, L1_SLOTS * sizeof(L1Slot) + 64u);
    if (!bc->l1_raw) {
        free(bc);
        return NULL;
    }
    bc->l1 = (L1Slot *)(((uintptr_t)bc->l1_raw + 63u) & ~(uintptr_t)63u);
    bc->l2g_raw = calloc(1, (size_t)L2G_SLOTS * sizeof(L2Gt8Slot) + 64u);
    if (!bc->l2g_raw) {
        free(bc->l1_raw);
        free(bc);
        return NULL;
    }
    bc->l2g = (L2Gt8Slot *)(((uintptr_t)bc->l2g_raw + 63u) & ~(uintptr_t)63u);
    bc->str_a = (uint8_t *)malloc(BC_STR_CAP);
    bc->tok_a = (uint32_t *)malloc(BC_TOK_CAP * sizeof(uint32_t));
    if (!bc->str_a || !bc->tok_a) {
        free(bc->l1_raw); free(bc->l2g_raw); free(bc->str_a); free(bc->tok_a); free(bc);
        return NULL;
    }
    return bc;
}

void bpe_bc_free(BpeCache *bc) {
    if (!bc) return;
    free(bc->l1_raw);
    free(bc->l2g_raw);
    free(bc->str_a);
    free(bc->tok_a);
    free(bc);
}

typedef struct {
    uint32_t rank;
    int32_t pos;
    uint32_t a, b;
} HeapItem;

static inline int heap_less(HeapItem x, HeapItem y) {
    return (x.rank < y.rank) || (x.rank == y.rank && x.pos < y.pos);
}

static int heap_push(HeapItem **h, size_t *len, size_t *cap, HeapItem it) {
    if (*len >= *cap) {
        size_t nc = (*cap) ? (*cap) * 2 : 1024;
        HeapItem *grown = (HeapItem *)realloc(*h, nc * sizeof(HeapItem));
        if (!grown) return 0;
        *h = grown;
        *cap = nc;
    }
    size_t i = (*len)++;
    HeapItem *arr = *h;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!heap_less(it, arr[p])) break;
        arr[i] = arr[p];
        i = p;
    }
    arr[i] = it;
    return 1;
}

static HeapItem heap_pop(HeapItem *arr, size_t *len) {
    HeapItem top = arr[0];
    size_t n = --(*len);
    if (n > 0) {
        HeapItem x = arr[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t best = (r < n && heap_less(arr[r], arr[l])) ? r : l;
            if (!heap_less(arr[best], x)) break;
            arr[i] = arr[best];
            i = best;
        }
        arr[i] = x;
    }
    return top;
}

void bpe_encode_long_piece(const BpeModel *m, const uint8_t *p, size_t len, TokBuf *out) {
    uint32_t *ids = (uint32_t *)malloc(len * sizeof(uint32_t));
    int32_t *prev = (int32_t *)malloc(len * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc(len * sizeof(int32_t));
    uint8_t *alive = (uint8_t *)malloc(len);
    if (!ids || !prev || !next || !alive) {
        free(ids); free(prev); free(next); free(alive);
        out->err = 1;
        return;
    }
    for (size_t i = 0; i < len; i++) {
        ids[i] = m->byte_to_id[p[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        alive[i] = 1;
    }
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < len; i++) {
        uint32_t rk, mg;
        if (merge_lookup(m, ids[i], ids[i + 1], &rk, &mg)) {
            if (!heap_push(&heap, &hlen, &hcap, (HeapItem){rk, (int32_t)i, ids[i], ids[i + 1]})) {
                out->err = 1;
                break;
            }
        }
    }
    while (!out->err && hlen > 0) {
        HeapItem it = heap_pop(heap, &hlen);
        int32_t i = it.pos;
        if (!alive[i]) continue;
        int32_t j = next[i];
        if (j < 0 || !alive[j] || ids[i] != it.a || ids[j] != it.b) continue;
        uint32_t rk, mg;
        if (!merge_lookup(m, ids[i], ids[j], &rk, &mg) || rk != it.rank) continue;
        ids[i] = mg;
        alive[j] = 0;
        int32_t nj = next[j];
        next[i] = nj;
        if (nj >= 0) prev[nj] = i;
        int32_t pi = prev[i];
        if (pi >= 0 && merge_lookup(m, ids[pi], ids[i], &rk, &mg)) {
            if (!heap_push(&heap, &hlen, &hcap, (HeapItem){rk, pi, ids[pi], ids[i]})) { out->err = 1; break; }
        }
        if (nj >= 0 && merge_lookup(m, ids[i], ids[nj], &rk, &mg)) {
            if (!heap_push(&heap, &hlen, &hcap, (HeapItem){rk, i, ids[i], ids[nj]})) { out->err = 1; break; }
        }
    }
    if (!out->err) {
        for (int32_t i = 0; i >= 0; i = next[i]) out->data[out->len++] = ids[i];
    }
    free(heap); free(ids); free(prev); free(next); free(alive);
}

#define MAX_TASKS 256

typedef struct {
    int in_chunk;
    int64_t r0, r1;
    TokBuf out;
    int32_t *offs32;
    int64_t kept_rows;
    int err;
} TokChunkTask;

typedef struct {
    const BpeModel *m;
    const uint8_t *const *chunk_data;
    const int64_t *chunk_data_lens;
    const void *const *chunk_offs;
    const int *chunk_is_large;
    int add_eos, truncate;
    uint32_t eos_id, cap;
    TokChunkTask *tasks;
    int n_tasks, next_task;
} TokChunkPool;

static void *tok_chunk_worker(void *arg) {
    TokChunkPool *pool = (TokChunkPool *)arg;
    BpeCache *bc = bpe_bc_alloc();
    if (!bc) return NULL;
    for (;;) {
        int ti = __sync_fetch_and_add(&pool->next_task, 1);
        if (ti >= pool->n_tasks) break;
        TokChunkTask *t = &pool->tasks[ti];
        int ci = t->in_chunk;
        const uint8_t *text_data = pool->chunk_data[ci];
        const uint8_t *buf_end = text_data + pool->chunk_data_lens[ci];
        int is_large = pool->chunk_is_large[ci];
        const int32_t *o32 = is_large ? NULL : (const int32_t *)pool->chunk_offs[ci];
        const int64_t *o64 = is_large ? (const int64_t *)pool->chunk_offs[ci] : NULL;
        int64_t nrows = t->r1 - t->r0;
        t->offs32 = (int32_t *)malloc((size_t)(nrows + 1) * sizeof(int32_t));
        size_t est_bytes = is_large
            ? (size_t)(o64[t->r1] - o64[t->r0])
            : (size_t)(o32[t->r1] - o32[t->r0]);
        t->out.cap = est_bytes / 4 + (size_t)nrows + 65536;
        t->out.data = (uint32_t *)malloc(t->out.cap * sizeof(uint32_t));
        t->out.len = 0;
        t->out.err = 0;
        if (!t->offs32 || !t->out.data) { t->err = 1; continue; }
        t->offs32[0] = 0;
        int64_t kept = 0;
        for (int64_t i = 0; i < nrows; i++) {
            int64_t r = t->r0 + i;
            int64_t b0 = is_large ? o64[r] : (int64_t)o32[r];
            int64_t b1 = is_large ? o64[r + 1] : (int64_t)o32[r + 1];
            size_t before = t->out.len;
            if (b1 > b0 && (!pool->truncate || pool->cap > 0)) {
                size_t stop_at = pool->truncate ? (before + (size_t)pool->cap) : 0;
                bpe_encode_doc(pool->m, text_data + b0, (size_t)(b1 - b0), buf_end, bc, &t->out, stop_at);
                if (t->out.err) { t->err = 1; break; }
            }
            if (pool->truncate && t->out.len - before > pool->cap) {
                t->out.len = before + pool->cap;
            }
            if (pool->add_eos) {
                if (!tb_ensure(&t->out, 1)) { t->err = 1; break; }
                t->out.data[t->out.len++] = pool->eos_id;
            }
            if (t->out.len > 2000000000ULL) { t->err = 1; break; }
            if (t->out.len > before) {
                t->offs32[++kept] = (int32_t)t->out.len;
            }
        }
        t->kept_rows = kept;
    }
    bpe_bc_free(bc);
    return NULL;
}

typedef struct {
    int n_chunks;
    TokChunkTask tasks[MAX_TASKS];
} ChunkedTokResult;

HALO_EXPORT void chunked_tok_free(void *handle) {
    ChunkedTokResult *res = (ChunkedTokResult *)handle;
    if (!res) return;
    for (int i = 0; i < res->n_chunks; i++) {
        free(res->tasks[i].out.data);
        free(res->tasks[i].offs32);
    }
    free(res);
}

HALO_EXPORT void *bpe_encode_multi_chunk_mt(
    const void *model_handle,
    const uint8_t *const *chunk_data,
    const int64_t *chunk_data_lens,
    const void *const *chunk_offs,
    const int *chunk_is_large,
    const int64_t *chunk_nrows,
    int n_in_chunks,
    int add_eos,
    uint32_t eos_id,
    int truncate,
    uint32_t cap,
    int n_threads,
    int *out_n_chunks,
    int64_t *out_rows,
    int64_t *out_toks,
    void **out_offs_ptrs,
    void **out_vals_ptrs
) {
    int64_t grand_rows = 0;
    int64_t grand_bytes = 0;
    for (int ci = 0; ci < n_in_chunks; ci++) {
        int64_t nr = chunk_nrows[ci];
        if (nr <= 0) continue;
        grand_rows += nr;
        if (chunk_is_large[ci]) {
            const int64_t *o64 = (const int64_t *)chunk_offs[ci];
            grand_bytes += o64[nr] - o64[0];
        } else {
            const int32_t *o32 = (const int32_t *)chunk_offs[ci];
            grand_bytes += (int64_t)o32[nr] - (int64_t)o32[0];
        }
    }
    if (grand_rows <= 0) {
        *out_n_chunks = 0;
        return calloc(1, sizeof(ChunkedTokResult));
    }
    const BpeModel *m = (const BpeModel *)model_handle;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (grand_rows < 256) n_threads = 1;

    int target_total = (n_threads == 1) ? n_in_chunks : (n_threads * 3);
    if (target_total < n_in_chunks) target_total = n_in_chunks;
    if (target_total > MAX_TASKS) target_total = MAX_TASKS;

    ChunkedTokResult *res = (ChunkedTokResult *)calloc(1, sizeof(ChunkedTokResult));
    if (!res) return NULL;
    int actual = 0;
    for (int ci = 0; ci < n_in_chunks; ci++) {
        int64_t nr = chunk_nrows[ci];
        if (nr <= 0) continue;
        int is_large = chunk_is_large[ci];
        const int32_t *o32 = is_large ? NULL : (const int32_t *)chunk_offs[ci];
        const int64_t *o64 = is_large ? (const int64_t *)chunk_offs[ci] : NULL;
        int64_t base_byte = is_large ? o64[0] : (int64_t)o32[0];
        int64_t cbytes = (is_large ? o64[nr] : (int64_t)o32[nr]) - base_byte;
        int min_by_size = (int)(cbytes / (64LL << 20)) + 1;
        int share = (grand_bytes > 0) ? (int)((cbytes * target_total + grand_bytes - 1) / grand_bytes) : 1;
        if (share < min_by_size) share = min_by_size;
        if (share < 1) share = 1;
        if (share > (int)nr) share = (int)nr;
        int max_avail = MAX_TASKS - actual - (n_in_chunks - 1 - ci);
        if (max_avail < 1) max_avail = 1;
        if (share > max_avail) share = max_avail;
        if (actual >= MAX_TASKS) { chunked_tok_free(res); return NULL; }

        int64_t prev_r = 0;
        for (int t = 1; t <= share; t++) {
            int64_t cut = nr;
            if (t < share) {
                int64_t target = base_byte + (cbytes * t) / share;
                int64_t lo = prev_r, hi = nr;
                while (lo < hi) {
                    int64_t mid = lo + ((hi - lo) >> 1);
                    int64_t v = is_large ? o64[mid] : (int64_t)o32[mid];
                    if (v < target) lo = mid + 1;
                    else hi = mid;
                }
                cut = lo;
            }
            if (cut > prev_r) {
                res->tasks[actual].in_chunk = ci;
                res->tasks[actual].r0 = prev_r;
                res->tasks[actual].r1 = cut;
                actual++;
                prev_r = cut;
            }
        }
    }
    res->n_chunks = actual;
    TokChunkPool pool = {
        m, chunk_data, chunk_data_lens, chunk_offs, chunk_is_large,
        add_eos, truncate, eos_id, cap, res->tasks, actual, 0
    };
    pthread_t ths[32];
    if (n_threads == 1 || actual == 1) {
        tok_chunk_worker(&pool);
    } else {
        int nt = (n_threads < actual) ? n_threads : actual;
        for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, tok_chunk_worker, &pool);
        for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    }
    for (int i = 0; i < actual; i++) {
        if (res->tasks[i].err || res->tasks[i].out.err) {
            chunked_tok_free(res);
            return NULL;
        }
    }
    *out_n_chunks = actual;
    for (int i = 0; i < actual; i++) {
        out_rows[i] = res->tasks[i].kept_rows;
        out_toks[i] = (int64_t)res->tasks[i].out.len;
        out_offs_ptrs[i] = (void *)res->tasks[i].offs32;
        out_vals_ptrs[i] = (void *)res->tasks[i].out.data;
    }
    return (void *)res;
}

HALO_EXPORT void *bpe_encode_chunked_mt(
    const void *model_handle,
    const uint8_t *text_data,
    int64_t text_data_len,
    const void *text_offs,
    int is_large,
    int64_t n_rows,
    int add_eos,
    uint32_t eos_id,
    int truncate,
    uint32_t cap,
    int n_threads,
    int *out_n_chunks,
    int64_t *chunk_rows,
    int64_t *chunk_toks,
    void **chunk_offs_ptrs,
    void **chunk_vals_ptrs
) {
    return bpe_encode_multi_chunk_mt(
        model_handle, &text_data, &text_data_len, &text_offs, &is_large, &n_rows, 1,
        add_eos, eos_id, truncate, cap, n_threads,
        out_n_chunks, chunk_rows, chunk_toks, chunk_offs_ptrs, chunk_vals_ptrs
    );
}
"""

# -------------------- TU 4: Fused Early-Stop Encode + Exact TRL FIFO BFD Pack (-O1) --------------------

_C_BPE_BFD_SOURCE = r"""
#include "bpe_common.h"

typedef struct {
    int32_t len;
    int32_t idx;
} DocLenIdx;

static int cmp_doc_desc(const void *a, const void *b) {
    const DocLenIdx *x = (const DocLenIdx *)a;
    const DocLenIdx *y = (const DocLenIdx *)b;
    if (x->len != y->len) return (y->len > x->len) ? 1 : -1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

typedef struct {
    int32_t *out_ids;
    int32_t *out_row_offs;
    int32_t *out_seq_lens;
    int32_t *out_seq_offs;
    int64_t n_bins, n_toks, n_seqs;
    int err;
} FusedBatchOut;

typedef struct {
    const BpeModel *m;
    const uint8_t *text_data;
    const uint8_t *buf_end;
    const int32_t *o32;
    const int64_t *o64;
    int is_large;
    int64_t n_docs;
    int32_t seq_length;
    int32_t batch_rows;
    int add_eos;
    uint32_t eos_id;
    FusedBatchOut *batches;
    int n_batches;
    int next_batch;
} FusedBfdPool;

static void *fused_bfd_worker(void *arg) {
    FusedBfdPool *pool = (FusedBfdPool *)arg;
    int32_t seq_len = pool->seq_length;
    int32_t B = pool->batch_rows;

    BpeCache *bc = bpe_bc_alloc();
    size_t lcap = (size_t)B * (size_t)(seq_len < 2048 ? seq_len : 2048) + 4096;
    if (lcap > 4 * 1024 * 1024) lcap = 4 * 1024 * 1024;
    TokBuf lbuf = {(uint32_t *)malloc(lcap * sizeof(uint32_t)), 0, lcap, 0};
    int64_t *doc_offs = (int64_t *)malloc((size_t)(B + 1) * sizeof(int64_t));

    int cap_sz = 1;
    while (cap_sz <= seq_len) cap_sz <<= 1;
    int32_t *tree = (int32_t *)malloc((size_t)(2 * cap_sz) * sizeof(int32_t));
    int32_t *space_head = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *space_tail = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *bin_space_next = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    DocLenIdx *sorted = (DocLenIdx *)malloc((size_t)B * sizeof(DocLenIdx));
    int32_t *bin_head = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *bin_tail = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *doc_next = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *bin_used = (int32_t *)malloc((size_t)B * sizeof(int32_t));

    int alloc_ok = (bc && lbuf.data && doc_offs && tree && space_head && space_tail &&
                    bin_space_next && sorted && bin_head && bin_tail && doc_next && bin_used);

    for (;;) {
        int bi = __sync_fetch_and_add(&pool->next_batch, 1);
        if (bi >= pool->n_batches) break;
        FusedBatchOut *bo = &pool->batches[bi];
        if (!alloc_ok) { bo->err = 1; continue; }

        int64_t s = (int64_t)bi * B;
        int64_t e = s + B;
        if (e > pool->n_docs) e = pool->n_docs;
        int32_t count = (int32_t)(e - s);

        lbuf.len = 0;
        lbuf.err = 0;
        doc_offs[0] = 0;
        int64_t batch_toks = 0;
        int32_t kept = 0;
        for (int32_t i = 0; i < count; i++) {
            int64_t r = s + i;
            int64_t b0 = pool->is_large ? pool->o64[r] : (int64_t)pool->o32[r];
            int64_t b1 = pool->is_large ? pool->o64[r + 1] : (int64_t)pool->o32[r + 1];
            size_t before = lbuf.len;
            if (b1 > b0) {
                bpe_encode_doc(pool->m, pool->text_data + b0, (size_t)(b1 - b0), pool->buf_end,
                               bc, &lbuf, before + (size_t)seq_len);
                if (lbuf.err) { bo->err = 1; break; }
            }
            size_t raw = lbuf.len - before;
            if (raw >= (size_t)seq_len) {
                lbuf.len = before + (size_t)seq_len;
                raw = (size_t)seq_len;
            } else if (pool->add_eos) {
                if (!tb_ensure(&lbuf, 1)) { bo->err = 1; break; }
                lbuf.data[lbuf.len++] = pool->eos_id;
                raw++;
            }
            if (raw > 0) {
                doc_offs[kept + 1] = (int64_t)lbuf.len;
                sorted[kept] = (DocLenIdx){(int32_t)raw, kept};
                kept++;
                batch_toks += (int64_t)raw;
            }
        }
        if (bo->err || batch_toks > 2000000000LL) { bo->err = 1; continue; }
        if (kept == 0) continue;

        qsort(sorted, (size_t)kept, sizeof(DocLenIdx), cmp_doc_desc);
        for (int i = 0; i < 2 * cap_sz; i++) tree[i] = -1;
        for (int i = 0; i <= seq_len; i++) { space_head[i] = -1; space_tail[i] = -1; }

        int32_t n_bins = 0;
        for (int32_t i = 0; i < kept; i++) {
            int32_t dl = sorted[i].len;
            int32_t di = sorted[i].idx;
            int32_t best_space = -1;
            if (tree[1] >= dl) {
                int node = 1;
                while (node < cap_sz) {
                    int lc = node << 1;
                    node = (tree[lc] >= dl) ? lc : (lc | 1);
                }
                best_space = node - cap_sz;
            }
            int32_t target_bin;
            if (best_space < 0) {
                target_bin = n_bins++;
                bin_head[target_bin] = di;
                bin_tail[target_bin] = di;
                doc_next[di] = -1;
                bin_used[target_bin] = dl;
            } else {
                target_bin = space_head[best_space];
                int32_t nxt = bin_space_next[target_bin];
                space_head[best_space] = nxt;
                if (nxt < 0) {
                    space_tail[best_space] = -1;
                    int node = cap_sz + best_space;
                    tree[node] = -1;
                    for (node >>= 1; node >= 1; node >>= 1) {
                        int32_t l = tree[node << 1], r = tree[(node << 1) | 1];
                        tree[node] = (l >= r) ? l : r;
                    }
                }
                doc_next[bin_tail[target_bin]] = di;
                bin_tail[target_bin] = di;
                doc_next[di] = -1;
                bin_used[target_bin] += dl;
            }
            int32_t rem = seq_len - bin_used[target_bin];
            if (rem > 0) {
                bin_space_next[target_bin] = -1;
                if (space_head[rem] < 0) {
                    space_head[rem] = target_bin;
                    space_tail[rem] = target_bin;
                    int node = cap_sz + rem;
                    tree[node] = rem;
                    for (node >>= 1; node >= 1; node >>= 1) {
                        int32_t l = tree[node << 1], r = tree[(node << 1) | 1];
                        tree[node] = (l >= r) ? l : r;
                    }
                } else {
                    bin_space_next[space_tail[rem]] = target_bin;
                    space_tail[rem] = target_bin;
                }
            }
        }

        bo->out_ids = (int32_t *)malloc((size_t)(batch_toks > 0 ? batch_toks : 1) * sizeof(int32_t));
        bo->out_row_offs = (int32_t *)malloc((size_t)(n_bins + 1) * sizeof(int32_t));
        bo->out_seq_lens = (int32_t *)malloc((size_t)(kept > 0 ? kept : 1) * sizeof(int32_t));
        bo->out_seq_offs = (int32_t *)malloc((size_t)(n_bins + 1) * sizeof(int32_t));
        if (!bo->out_ids || !bo->out_row_offs || !bo->out_seq_lens || !bo->out_seq_offs) {
            bo->err = 1;
            continue;
        }
        bo->out_row_offs[0] = 0;
        bo->out_seq_offs[0] = 0;
        int64_t tok_cur = 0, seq_cur = 0;
        for (int32_t b = 0; b < n_bins; b++) {
            for (int32_t di = bin_head[b]; di >= 0; di = doc_next[di]) {
                int64_t o0 = doc_offs[di];
                int64_t o1 = doc_offs[di + 1];
                int32_t dl = (int32_t)(o1 - o0);
                if (dl > 0) {
                    memcpy(bo->out_ids + tok_cur, lbuf.data + o0, (size_t)dl * sizeof(uint32_t));
                    tok_cur += dl;
                }
                bo->out_seq_lens[seq_cur++] = dl;
            }
            bo->out_row_offs[b + 1] = (int32_t)tok_cur;
            bo->out_seq_offs[b + 1] = (int32_t)seq_cur;
        }
        bo->n_bins = n_bins;
        bo->n_toks = tok_cur;
        bo->n_seqs = seq_cur;
    }

    free(lbuf.data); free(doc_offs);
    free(tree); free(space_head); free(space_tail); free(bin_space_next);
    free(sorted); free(bin_head); free(bin_tail); free(doc_next); free(bin_used);
    bpe_bc_free(bc);
    return NULL;
}

typedef struct {
    int n_batches;
    FusedBatchOut *batches;
} FusedBfdResult;

HALO_EXPORT void fused_bfd_free(void *handle) {
    FusedBfdResult *res = (FusedBfdResult *)handle;
    if (!res) return;
    for (int i = 0; i < res->n_batches; i++) {
        free(res->batches[i].out_ids);
        free(res->batches[i].out_row_offs);
        free(res->batches[i].out_seq_lens);
        free(res->batches[i].out_seq_offs);
    }
    free(res->batches);
    free(res);
}

HALO_EXPORT void *bpe_encode_and_pack_bfd_mt(
    const void *model_handle,
    const uint8_t *text_data,
    int64_t text_data_len,
    const void *text_offs,
    int is_large,
    int64_t n_docs,
    int32_t seq_length,
    int32_t batch_rows,
    int add_eos,
    uint32_t eos_id,
    int n_threads,
    int *out_n_batches,
    int64_t *b_bins,
    int64_t *b_toks,
    int64_t *b_seqs,
    void **b_ids,
    void **b_ro,
    void **b_sl,
    void **b_so
) {
    if (n_docs <= 0 || seq_length <= 0 || batch_rows <= 0) {
        *out_n_batches = 0;
        return calloc(1, sizeof(FusedBfdResult));
    }
    int n_batches = (int)((n_docs + batch_rows - 1) / batch_rows);
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_batches) n_threads = n_batches;
    if (n_threads > 32) n_threads = 32;

    FusedBfdResult *res = (FusedBfdResult *)calloc(1, sizeof(FusedBfdResult));
    if (!res) return NULL;
    res->n_batches = n_batches;
    res->batches = (FusedBatchOut *)calloc((size_t)n_batches, sizeof(FusedBatchOut));
    if (!res->batches) { free(res); return NULL; }

    FusedBfdPool pool = {
        (const BpeModel *)model_handle,
        text_data,
        text_data + text_data_len,
        is_large ? NULL : (const int32_t *)text_offs,
        is_large ? (const int64_t *)text_offs : NULL,
        is_large,
        n_docs,
        seq_length,
        batch_rows,
        add_eos,
        eos_id,
        res->batches,
        n_batches,
        0
    };
    pthread_t ths[32];
    if (n_threads == 1) {
        fused_bfd_worker(&pool);
    } else {
        for (int t = 0; t < n_threads; t++) pthread_create(&ths[t], NULL, fused_bfd_worker, &pool);
        for (int t = 0; t < n_threads; t++) pthread_join(ths[t], NULL);
    }
    for (int i = 0; i < n_batches; i++) {
        if (res->batches[i].err) {
            fused_bfd_free(res);
            return NULL;
        }
    }
    *out_n_batches = n_batches;
    for (int i = 0; i < n_batches; i++) {
        b_bins[i] = res->batches[i].n_bins;
        b_toks[i] = res->batches[i].n_toks;
        b_seqs[i] = res->batches[i].n_seqs;
        b_ids[i] = (void *)res->batches[i].out_ids;
        b_ro[i] = (void *)res->batches[i].out_row_offs;
        b_sl[i] = (void *)res->batches[i].out_seq_lens;
        b_so[i] = (void *)res->batches[i].out_seq_offs;
    }
    return (void *)res;
}
"""

# -------------------- TU 5: Dynamic Work-Stealing Decompressed-Pages -> BPE -> BFD -> Incremental writev Arrow IPC (-O1) --------------------

_C_BPE_IPC_SOURCE = r"""
#include "bpe_common.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/uio.h>
#include <unistd.h>

static inline uint32_t ipc_load_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline void ipc_store_i64_le(uint8_t *p, int64_t v) {
    memcpy(p, &v, 8);
}

static int ipc_verify_all_def_ones(const uint8_t *p, size_t start, size_t end, uint32_t n_vals) {
    if (n_vals == 0) return 1;
    if (start >= end) return 0;
    size_t pos = start;
    uint32_t seen = 0;
    while (seen < n_vals && pos < end) {
        uint64_t hdr = 0;
        unsigned shift = 0;
        while (pos < end) {
            uint8_t b = p[pos++];
            hdr |= (uint64_t)(b & 0x7fu) << shift;
            if (!(b & 0x80u)) break;
            shift += 7;
            if (shift > 35) return 0;
        }
        if (hdr & 1ULL) {
            uint64_t groups = hdr >> 1;
            uint64_t n = groups * 8;
            if (pos + groups > end) return 0;
            uint64_t need = (uint64_t)(n_vals - seen);
            uint64_t take = n < need ? n : need;
            uint64_t full = take >> 3;
            for (uint64_t g = 0; g < full; g++) {
                if (p[pos + g] != 0xffu) return 0;
            }
            unsigned rem = (unsigned)(take & 7ULL);
            if (rem) {
                uint8_t mask = (uint8_t)((1u << rem) - 1u);
                if ((p[pos + full] & mask) != mask) return 0;
            }
            pos += (size_t)groups;
            seen += (uint32_t)take;
        } else {
            uint64_t run = hdr >> 1;
            if (pos >= end || p[pos++] != 1u) return 0;
            uint64_t rem = (uint64_t)(n_vals - seen);
            seen += (uint32_t)(run < rem ? run : rem);
        }
    }
    return seen == n_vals;
}

static int ipc_write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int ipc_writev_all_fd(int fd, struct iovec *iov, int iovcnt) {
    int idx = 0;
    while (idx < iovcnt) {
        ssize_t n = writev(fd, iov + idx, iovcnt - idx);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (idx < iovcnt && rem > 0) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return 0;
}

static int write_ipc_rb_2list_i32(
    int fd,
    const uint8_t *rb_tmpl,
    size_t rb_tmpl_len,
    int64_t n_bins,
    int64_t n_toks,
    int64_t n_seqs,
    const int32_t *id_offs,
    const int32_t *id_vals,
    const int32_t *sl_offs,
    const int32_t *sl_vals
) {
    static const uint8_t ZEROS[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (rb_tmpl_len != 280u) return -1;
    uint8_t hdr[288];
    uint32_t cont = 0xffffffffu;
    uint32_t mlen = 280u;
    memcpy(hdr, &cont, 4);
    memcpy(hdr + 4, &mlen, 4);
    memcpy(hdr + 8, rb_tmpl, 280u);

    int64_t l0 = (n_bins + 1) * 4LL;
    int64_t l1 = n_toks * 4LL;
    int64_t l2 = (n_bins + 1) * 4LL;
    int64_t l3 = n_seqs * 4LL;
    int64_t p0 = (8 - (l0 & 7)) & 7;
    int64_t p1 = (8 - (l1 & 7)) & 7;
    int64_t p2 = (8 - (l2 & 7)) & 7;
    int64_t p3 = (8 - (l3 & 7)) & 7;
    int64_t o0 = 0;
    int64_t o1 = o0 + l0 + p0;
    int64_t o2 = o1 + l1 + p1;
    int64_t o3 = o2 + l2 + p2;
    int64_t body_len = o3 + l3 + p3;

    uint8_t *m = hdr + 8;
    ipc_store_i64_le(m + 32, body_len);
    ipc_store_i64_le(m + 64, n_bins);
    ipc_store_i64_le(m + 80, 0);    ipc_store_i64_le(m + 88, 0);
    ipc_store_i64_le(m + 96, o0);   ipc_store_i64_le(m + 104, l0);
    ipc_store_i64_le(m + 112, o1);  ipc_store_i64_le(m + 120, 0);
    ipc_store_i64_le(m + 128, o1);  ipc_store_i64_le(m + 136, l1);
    ipc_store_i64_le(m + 144, o2);  ipc_store_i64_le(m + 152, 0);
    ipc_store_i64_le(m + 160, o2);  ipc_store_i64_le(m + 168, l2);
    ipc_store_i64_le(m + 176, o3);  ipc_store_i64_le(m + 184, 0);
    ipc_store_i64_le(m + 192, o3);  ipc_store_i64_le(m + 200, l3);
    ipc_store_i64_le(m + 216, n_bins); ipc_store_i64_le(m + 224, 0);
    ipc_store_i64_le(m + 232, n_toks); ipc_store_i64_le(m + 240, 0);
    ipc_store_i64_le(m + 248, n_bins); ipc_store_i64_le(m + 256, 0);
    ipc_store_i64_le(m + 264, n_seqs); ipc_store_i64_le(m + 272, 0);

    struct iovec iov[9];
    int n_iov = 0;
    iov[n_iov++] = (struct iovec){hdr, 288u};
    if (l0 > 0) iov[n_iov++] = (struct iovec){(void *)id_offs, (size_t)l0};
    if (p0 > 0) iov[n_iov++] = (struct iovec){(void *)ZEROS, (size_t)p0};
    if (l1 > 0) iov[n_iov++] = (struct iovec){(void *)id_vals, (size_t)l1};
    if (p1 > 0) iov[n_iov++] = (struct iovec){(void *)ZEROS, (size_t)p1};
    if (l2 > 0) iov[n_iov++] = (struct iovec){(void *)sl_offs, (size_t)l2};
    if (p2 > 0) iov[n_iov++] = (struct iovec){(void *)ZEROS, (size_t)p2};
    if (l3 > 0) iov[n_iov++] = (struct iovec){(void *)sl_vals, (size_t)l3};
    if (p3 > 0) iov[n_iov++] = (struct iovec){(void *)ZEROS, (size_t)p3};
    return ipc_writev_all_fd(fd, iov, n_iov);
}

typedef struct {
    int32_t len;
    int32_t idx;
} IpcDocLenIdx;

static int ipc_cmp_doc_desc(const void *a, const void *b) {
    const IpcDocLenIdx *x = (const IpcDocLenIdx *)a;
    const IpcDocLenIdx *y = (const IpcDocLenIdx *)b;
    if (x->len != y->len) return (y->len > x->len) ? 1 : -1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

typedef struct {
    int64_t n_bins, n_toks, n_seqs;
    int32_t *out_ids;
    int32_t *out_row_offs;
    int32_t *out_seq_lens;
    int32_t *out_seq_offs;
} BatchIpcOut;

static void free_batch_ipc_out(BatchIpcOut *bo) {
    if (!bo) return;
    free(bo->out_ids);
    free(bo->out_row_offs);
    free(bo->out_seq_lens);
    free(bo->out_seq_offs);
    free(bo);
}

typedef struct {
    pthread_mutex_t lock;
    int fd;
    int b0, b1;
    int next_write_b;
    int64_t total_bins;
    int64_t total_kept;
} IpcShard;

typedef const uint8_t *(*PageAcquire)(int);
typedef void (*PageRelease)(int); /* -1 cancels pending acquires. */

typedef struct {
    const BpeModel *m;
    const uint8_t *const *page_ptrs;
    const uint32_t *page_lens;
    const uint32_t *page_nvals;
    const uint32_t *page_data_pos;
    const int64_t *page_row_starts;
    int n_pages;
    int has_def;
    PageAcquire acquire;
    PageRelease release;
    const uint8_t *dict_data;
    int64_t dict_data_len;
    const void *dict_offs;
    int dict_is_large;
    int64_t dict_rows;
    int64_t n_docs;
    int32_t seq_length;
    int32_t batch_rows;
    int add_eos;
    uint32_t eos_id;
    const uint8_t *rb_tmpl;
    size_t rb_tmpl_len;
    int n_batches;
    int n_shards;
    int *batch_to_shard;
    BatchIpcOut **ready;
    IpcShard shards[16];
    int next_batch;
    int err;
} PagesBfdIpcPool;

static void fail_pages_bfd_ipc(PagesBfdIpcPool *pool) {
    if (!__atomic_exchange_n(&pool->err, 1, __ATOMIC_RELAXED) && pool->release) {
        pool->release(-1);
    }
}

static int page_value_offset(const uint8_t *raw, uint32_t uncomp, uint32_t nv, int has_def, uint32_t *pos) {
    *pos = 0;
    if (has_def) {
        if (uncomp < 4u) return -1;
        uint32_t def_len = ipc_load_u32_le(raw);
        if (def_len > uncomp - 4u) return -1;
        *pos = 4u + def_len;
        if (!ipc_verify_all_def_ones(raw, 4u, *pos, nv)) return -1;
    }
    return (int64_t)uncomp - (int64_t)*pos - 4LL * (int64_t)nv < 0 ? -1 : 0;
}

static void flush_ready_shard(PagesBfdIpcPool *pool, IpcShard *sd) {
    while (sd->next_write_b < sd->b1) {
        BatchIpcOut *bo = __atomic_load_n(&pool->ready[sd->next_write_b], __ATOMIC_ACQUIRE);
        if (!bo) break;
        __atomic_store_n(&pool->ready[sd->next_write_b], (BatchIpcOut *)NULL, __ATOMIC_RELAXED);
        if (bo->n_bins > 0 && !__atomic_load_n(&pool->err, __ATOMIC_RELAXED)) {
            if (write_ipc_rb_2list_i32(
                    sd->fd, pool->rb_tmpl, pool->rb_tmpl_len,
                    bo->n_bins, bo->n_toks, bo->n_seqs,
                    bo->out_row_offs, bo->out_ids, bo->out_seq_offs, bo->out_seq_lens
                ) != 0) {
                fail_pages_bfd_ipc(pool);
            } else {
                sd->total_bins += bo->n_bins;
                sd->total_kept += bo->n_seqs;
            }
        }
        free_batch_ipc_out(bo);
        sd->next_write_b++;
    }
}

static int find_page_for_row(const int64_t *row_starts, int n_pages, int64_t r) {
    int lo = 0, hi = n_pages;
    while (lo + 1 < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (row_starts[mid] <= r) lo = mid;
        else hi = mid;
    }
    return lo;
}

static void *pages_bfd_ipc_worker(void *arg) {
    PagesBfdIpcPool *pool = (PagesBfdIpcPool *)arg;
    int32_t seq_len = pool->seq_length;
    int32_t B = pool->batch_rows;
    const int32_t *do32 = pool->dict_is_large ? NULL : (const int32_t *)pool->dict_offs;
    const int64_t *do64 = pool->dict_is_large ? (const int64_t *)pool->dict_offs : NULL;
    const uint8_t *dict_end = pool->dict_data ? (pool->dict_data + pool->dict_data_len) : NULL;

    BpeCache *bc = bpe_bc_alloc();
    size_t lcap = (size_t)B * (size_t)(seq_len < 2048 ? seq_len : 2048) + 4096u;
    if (lcap > 4u * 1024u * 1024u) lcap = 4u * 1024u * 1024u;
    TokBuf lbuf = {(uint32_t *)malloc(lcap * sizeof(uint32_t)), 0, lcap, 0};
    int64_t *doc_offs = (int64_t *)malloc((size_t)(B + 1) * sizeof(int64_t));

    int cap_sz = 1;
    while (cap_sz <= seq_len) cap_sz <<= 1;
    int32_t *tree = (int32_t *)malloc((size_t)(2 * cap_sz) * sizeof(int32_t));
    int32_t *space_head = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *space_tail = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *bin_space_next = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    IpcDocLenIdx *sorted = (IpcDocLenIdx *)malloc((size_t)B * sizeof(IpcDocLenIdx));
    int32_t *bin_head = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *bin_tail = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *doc_next = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t *bin_used = (int32_t *)malloc((size_t)B * sizeof(int32_t));

    if (!bc || !lbuf.data || !doc_offs || !tree || !space_head || !space_tail ||
        !bin_space_next || !sorted || !bin_head || !bin_tail || !doc_next || !bin_used) {
        fail_pages_bfd_ipc(pool);
        goto cleanup;
    }

    for (;;) {
        if (__atomic_load_n(&pool->err, __ATOMIC_RELAXED)) break;
        int bi = __sync_fetch_and_add(&pool->next_batch, 1);
        if (bi >= pool->n_batches) break;

        int64_t s = (int64_t)bi * B;
        int64_t e = s + B;
        if (e > pool->n_docs) e = pool->n_docs;
        int32_t count = (int32_t)(e - s);

        lbuf.len = 0;
        lbuf.err = 0;
        doc_offs[0] = 0;
        int64_t batch_toks = 0;
        int32_t kept = 0;

        int cur_page = -1;
        uint32_t cur_pos = 0;
        uint32_t cur_local = 0;
        const uint8_t *cur_raw = NULL;
        uint32_t cur_uncomp = 0;
        uint32_t cur_nv = 0;
        int ok = 1;

        for (int32_t i = 0; i < count; i++) {
            int64_t r = s + i;
            const uint8_t *doc_p = NULL;
            const uint8_t *doc_buf_end = NULL;
            size_t doc_len = 0;
            if (r < pool->dict_rows) {
                int64_t b0 = pool->dict_is_large ? do64[r] : (int64_t)do32[r];
                int64_t b1 = pool->dict_is_large ? do64[r + 1] : (int64_t)do32[r + 1];
                doc_p = pool->dict_data + b0;
                doc_len = (size_t)(b1 - b0);
                doc_buf_end = dict_end;
            } else {
                if (cur_page < 0 || cur_local >= cur_nv) {
                    if (cur_page < 0) {
                        if (pool->n_pages <= 0) { ok = 0; break; }
                        cur_page = find_page_for_row(pool->page_row_starts, pool->n_pages, r);
                    } else {
                        if (cur_pos != cur_uncomp) { ok = 0; break; }
                        if (pool->release) pool->release(cur_page);
                        cur_raw = NULL;
                        cur_page++;
                    }
                    if (cur_page >= pool->n_pages || r < pool->page_row_starts[cur_page]) { ok = 0; break; }
                    cur_uncomp = pool->page_lens[cur_page];
                    cur_nv = pool->page_nvals[cur_page];
                    if (pool->acquire) {
                        cur_raw = pool->acquire(cur_page);
                        if (!cur_raw || page_value_offset(cur_raw, cur_uncomp, cur_nv, pool->has_def, &cur_pos)) {
                            ok = 0; break;
                        }
                    } else {
                        cur_raw = pool->page_ptrs[cur_page];
                        cur_pos = pool->page_data_pos[cur_page];
                    }
                    int64_t target_local = r - pool->page_row_starts[cur_page];
                    if (target_local < 0 || target_local >= (int64_t)cur_nv) { ok = 0; break; }
                    for (uint32_t skip = 0; skip < (uint32_t)target_local; skip++) {
                        if (cur_uncomp - cur_pos < 4u) { ok = 0; break; }
                        uint32_t sl = ipc_load_u32_le(cur_raw + cur_pos);
                        cur_pos += 4u;
                        if (sl > cur_uncomp - cur_pos) { ok = 0; break; }
                        cur_pos += sl;
                    }
                    if (!ok) break;
                    cur_local = (uint32_t)target_local;
                }
                if (cur_uncomp - cur_pos < 4u) { ok = 0; break; }
                uint32_t slen = ipc_load_u32_le(cur_raw + cur_pos);
                cur_pos += 4u;
                if (slen > cur_uncomp - cur_pos) { ok = 0; break; }
                doc_p = cur_raw + cur_pos;
                doc_len = (size_t)slen;
                doc_buf_end = cur_raw + cur_uncomp;
                cur_pos += slen;
                cur_local++;
                if (cur_local == cur_nv && cur_pos != cur_uncomp) { ok = 0; break; }
            }

            /* Empty strings are filtered before 1,000-row BFD batching on the standard path: fail closed. */
            if (doc_len == 0) { ok = 0; break; }
            size_t before = lbuf.len;
            bpe_encode_doc(pool->m, doc_p, doc_len, doc_buf_end, bc, &lbuf, before + (size_t)seq_len);
            if (lbuf.err) { ok = 0; break; }
            size_t raw = lbuf.len - before;
            if (raw == 0) { ok = 0; break; }
            if (raw >= (size_t)seq_len) {
                lbuf.len = before + (size_t)seq_len;
                raw = (size_t)seq_len;
            } else if (pool->add_eos) {
                if (!tb_ensure(&lbuf, 1u)) { ok = 0; break; }
                lbuf.data[lbuf.len++] = pool->eos_id;
                raw++;
            }
            doc_offs[kept + 1] = (int64_t)lbuf.len;
            sorted[kept] = (IpcDocLenIdx){(int32_t)raw, kept};
            kept++;
            batch_toks += (int64_t)raw;
        }
        if (cur_raw && pool->release) pool->release(cur_page);
        if (!ok || batch_toks > 2000000000LL) {
            fail_pages_bfd_ipc(pool);
            break;
        }

        BatchIpcOut *bo = (BatchIpcOut *)calloc(1, sizeof(BatchIpcOut));
        if (!bo) {
            fail_pages_bfd_ipc(pool);
            break;
        }

        if (kept > 0) {
            qsort(sorted, (size_t)kept, sizeof(IpcDocLenIdx), ipc_cmp_doc_desc);
            for (int i = 0; i < 2 * cap_sz; i++) tree[i] = -1;
            for (int i = 0; i <= seq_len; i++) { space_head[i] = -1; space_tail[i] = -1; }

            int32_t n_bins = 0;
            for (int32_t i = 0; i < kept; i++) {
                int32_t dl = sorted[i].len;
                int32_t di = sorted[i].idx;
                int32_t best_space = -1;
                if (tree[1] >= dl) {
                    int node = 1;
                    while (node < cap_sz) {
                        int lc = node << 1;
                        node = (tree[lc] >= dl) ? lc : (lc | 1);
                    }
                    best_space = node - cap_sz;
                }
                int32_t target_bin;
                if (best_space < 0) {
                    target_bin = n_bins++;
                    bin_head[target_bin] = di;
                    bin_tail[target_bin] = di;
                    doc_next[di] = -1;
                    bin_used[target_bin] = dl;
                } else {
                    target_bin = space_head[best_space];
                    int32_t nxt = bin_space_next[target_bin];
                    space_head[best_space] = nxt;
                    if (nxt < 0) {
                        space_tail[best_space] = -1;
                        int node = cap_sz + best_space;
                        tree[node] = -1;
                        for (node >>= 1; node >= 1; node >>= 1) {
                            int32_t l = tree[node << 1], r = tree[(node << 1) | 1];
                            tree[node] = (l >= r) ? l : r;
                        }
                    }
                    doc_next[bin_tail[target_bin]] = di;
                    bin_tail[target_bin] = di;
                    doc_next[di] = -1;
                    bin_used[target_bin] += dl;
                }
                int32_t rem = seq_len - bin_used[target_bin];
                if (rem > 0) {
                    bin_space_next[target_bin] = -1;
                    if (space_head[rem] < 0) {
                        space_head[rem] = target_bin;
                        space_tail[rem] = target_bin;
                        int node = cap_sz + rem;
                        tree[node] = rem;
                        for (node >>= 1; node >= 1; node >>= 1) {
                            int32_t l = tree[node << 1], r = tree[(node << 1) | 1];
                            tree[node] = (l >= r) ? l : r;
                        }
                    } else {
                        bin_space_next[space_tail[rem]] = target_bin;
                        space_tail[rem] = target_bin;
                    }
                }
            }

            bo->out_ids = (int32_t *)malloc((size_t)(batch_toks ? batch_toks : 1) * sizeof(int32_t));
            bo->out_row_offs = (int32_t *)malloc((size_t)(n_bins + 1) * sizeof(int32_t));
            bo->out_seq_lens = (int32_t *)malloc((size_t)(kept ? kept : 1) * sizeof(int32_t));
            bo->out_seq_offs = (int32_t *)malloc((size_t)(n_bins + 1) * sizeof(int32_t));
            if (!bo->out_ids || !bo->out_row_offs || !bo->out_seq_lens || !bo->out_seq_offs) {
                free_batch_ipc_out(bo);
                fail_pages_bfd_ipc(pool);
                break;
            }
            bo->out_row_offs[0] = 0;
            bo->out_seq_offs[0] = 0;
            int64_t tok_cur = 0, seq_cur = 0;
            for (int32_t b = 0; b < n_bins; b++) {
                for (int32_t di = bin_head[b]; di >= 0; di = doc_next[di]) {
                    int64_t o0 = doc_offs[di];
                    int64_t o1 = doc_offs[di + 1];
                    int32_t dl = (int32_t)(o1 - o0);
                    if (dl > 0) {
                        memcpy(bo->out_ids + tok_cur, lbuf.data + o0, (size_t)dl * sizeof(uint32_t));
                        tok_cur += dl;
                    }
                    bo->out_seq_lens[seq_cur++] = dl;
                }
                bo->out_row_offs[b + 1] = (int32_t)tok_cur;
                bo->out_seq_offs[b + 1] = (int32_t)seq_cur;
            }
            bo->n_bins = n_bins;
            bo->n_toks = tok_cur;
            bo->n_seqs = seq_cur;
        }

        __atomic_store_n(&pool->ready[bi], bo, __ATOMIC_RELEASE);
        int sh = pool->batch_to_shard[bi];
        IpcShard *sd = &pool->shards[sh];
        if (pthread_mutex_trylock(&sd->lock) == 0) {
            flush_ready_shard(pool, sd);
            pthread_mutex_unlock(&sd->lock);
        }
    }

cleanup:
    free(lbuf.data); free(doc_offs);
    free(tree); free(space_head); free(space_tail); free(bin_space_next);
    free(sorted); free(bin_head); free(bin_tail); free(doc_next); free(bin_used);
    bpe_bc_free(bc);
    return NULL;
}

HALO_EXPORT int bpe_pages_to_bfd_ipc_mt(
    const void *model_handle,
    const uint8_t *const *page_ptrs,
    const uint32_t *page_lens,
    const uint32_t *page_nvals,
    int n_pages,
    int has_def,
    const uint8_t *dict_data,
    int64_t dict_data_len,
    const void *dict_offs,
    int dict_is_large,
    int64_t dict_rows,
    int64_t n_docs,
    int32_t seq_length,
    int32_t batch_rows,
    int add_eos,
    uint32_t eos_id,
    int n_threads,
    int decode_workers,
    PageAcquire acquire,
    PageRelease release,
    const char *out_dir,
    const uint8_t *schema_hdr,
    size_t schema_hdr_len,
    const uint8_t *rb_tmpl,
    size_t rb_tmpl_len,
    int *out_n_shards,
    int64_t *out_shard_bins,
    int64_t *out_shard_kept
) {
    if (n_docs <= 0 || seq_length <= 0 || batch_rows <= 0 || rb_tmpl_len != 280u) return -1;
    if (dict_rows > 0) {
        if (!dict_offs) return -1;
        if (dict_is_large) {
            const int64_t *o64 = (const int64_t *)dict_offs;
            for (int64_t r = 0; r < dict_rows; r++) {
                if (o64[r + 1] <= o64[r]) return -1;
            }
        } else {
            const int32_t *o32 = (const int32_t *)dict_offs;
            for (int64_t r = 0; r < dict_rows; r++) {
                if (o32[r + 1] <= o32[r]) return -1;
            }
        }
    }
    uint32_t *data_pos = (n_pages > 0) ? (uint32_t *)malloc((size_t)n_pages * sizeof(uint32_t)) : NULL;
    int64_t *row_starts = (n_pages > 0) ? (int64_t *)malloc((size_t)n_pages * sizeof(int64_t)) : NULL;
    if (n_pages > 0 && (!data_pos || !row_starts)) {
        free(data_pos); free(row_starts);
        return -1;
    }

    int64_t rc = dict_rows;
    for (int i = 0; i < n_pages; i++) {
        uint32_t nv = page_nvals[i];
        if (!acquire && page_value_offset(page_ptrs[i], page_lens[i], nv, has_def, &data_pos[i])) {
            free(data_pos); free(row_starts);
            return -1;
        }
        row_starts[i] = rc;
        rc += (int64_t)nv;
    }
    if (rc != n_docs) {
        free(data_pos); free(row_starts);
        return -1;
    }

    int n_batches = (int)((n_docs + batch_rows - 1) / batch_rows);
    int nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > n_batches) nt = n_batches;
    if (nt > 32) nt = 32;
    int n_shards = (n_batches <= 1) ? 1 : (nt < 16 ? nt : 16);

    int worker_budget = n_threads - decode_workers;
    if (nt > worker_budget) nt = worker_budget;
    if (nt < 1) { free(data_pos); free(row_starts); return -1; }

    PagesBfdIpcPool pool;
    memset(&pool, 0, sizeof(pool));
    pool.m = (const BpeModel *)model_handle;
    pool.page_ptrs = page_ptrs;
    pool.page_lens = page_lens;
    pool.page_nvals = page_nvals;
    pool.page_data_pos = data_pos;
    pool.page_row_starts = row_starts;
    pool.n_pages = n_pages;
    pool.has_def = has_def;
    pool.acquire = acquire;
    pool.release = release;
    pool.dict_data = dict_data;
    pool.dict_data_len = dict_data_len;
    pool.dict_offs = dict_offs;
    pool.dict_is_large = dict_is_large;
    pool.dict_rows = dict_rows;
    pool.n_docs = n_docs;
    pool.seq_length = seq_length;
    pool.batch_rows = batch_rows;
    pool.add_eos = add_eos;
    pool.eos_id = eos_id;
    pool.rb_tmpl = rb_tmpl;
    pool.rb_tmpl_len = rb_tmpl_len;
    pool.n_batches = n_batches;
    pool.n_shards = n_shards;

    pool.batch_to_shard = (int *)malloc((size_t)n_batches * sizeof(int));
    pool.ready = (BatchIpcOut **)calloc((size_t)n_batches, sizeof(BatchIpcOut *));
    if (!pool.batch_to_shard || !pool.ready) {
        free(pool.batch_to_shard); free(pool.ready);
        free(data_pos); free(row_starts);
        return -1;
    }

    int opened = 0;
    for (int s = 0; s < n_shards; s++) {
        IpcShard *sd = &pool.shards[s];
        sd->b0 = (s * n_batches) / n_shards;
        sd->b1 = ((s + 1) * n_batches) / n_shards;
        sd->next_write_b = sd->b0;
        sd->fd = -1;
        for (int bi = sd->b0; bi < sd->b1; bi++) pool.batch_to_shard[bi] = s;

        char fpath[4096];
        int fn_len = snprintf(fpath, sizeof(fpath), "%s/data-%05d-of-%05d.arrow", out_dir, s, n_shards);
        if (fn_len <= 0 || (size_t)fn_len >= sizeof(fpath)) { pool.err = 1; break; }
        int fd = open(fpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { pool.err = 1; break; }
        pthread_mutex_init(&sd->lock, NULL);
        sd->fd = fd;
        opened = s + 1;
        if (ipc_write_all_fd(fd, schema_hdr, schema_hdr_len) != 0) { pool.err = 1; break; }
    }

    if (!pool.err) {
        pthread_t ths[32];
        if (nt == 1) {
            pages_bfd_ipc_worker(&pool);
        } else {
            int started = 0;
            for (; started < nt; started++) {
                if (pthread_create(&ths[started], NULL, pages_bfd_ipc_worker, &pool) != 0) {
                    fail_pages_bfd_ipc(&pool);
                    break;
                }
            }
            for (int t = 0; t < started; t++) pthread_join(ths[t], NULL);
        }
    }

    static const uint8_t EOS_MARKER[8] = {0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00};
    for (int s = 0; s < opened; s++) {
        IpcShard *sd = &pool.shards[s];
        flush_ready_shard(&pool, sd);
        if (!pool.err && ipc_write_all_fd(sd->fd, EOS_MARKER, 8u) != 0) pool.err = 1;
        if (close(sd->fd) != 0) pool.err = 1;
        sd->fd = -1;
        pthread_mutex_destroy(&sd->lock);
    }
    for (int bi = 0; bi < n_batches; bi++) {
        if (pool.ready[bi]) free_batch_ipc_out(pool.ready[bi]);
    }
    free(pool.batch_to_shard);
    free(pool.ready);
    free(data_pos);
    free(row_starts);

    if (pool.err) {
        for (int s = 0; s < opened; s++) {
            char fpath[4096];
            int fn_len = snprintf(fpath, sizeof(fpath), "%s/data-%05d-of-%05d.arrow", out_dir, s, n_shards);
            if (fn_len > 0 && (size_t)fn_len < sizeof(fpath)) unlink(fpath);
        }
        return -1;
    }

    *out_n_shards = n_shards;
    for (int s = 0; s < n_shards; s++) {
        out_shard_bins[s] = pool.shards[s].total_bins;
        out_shard_kept[s] = pool.shards[s].total_kept;
    }
    return 0;
}
"""

_compiler_checked = False
_compiler_path: str | None = None

_pq_lock = threading.Lock()
_pq_build_thread: threading.Thread | None = None
_pq_ready = False
_pq_instance: ctypes.CDLL | None = None

_bpe_lock = threading.Lock()
_bpe_build_thread: threading.Thread | None = None
_bpe_ready = False
_bpe_instance: ctypes.CDLL | None = None

_ucp16_tables: tuple[bytes, bytes] | None = None


def _get_ucp16_tables() -> tuple[bytes, bytes]:
    global _ucp16_tables
    if _ucp16_tables is None:
        blob = zlib.decompress(base64.b85decode(_UCP16_ZLIB_B85))
        _ucp16_tables = (blob[:_UCP16_STAGE1_LEN], blob[_UCP16_STAGE1_LEN:])
    return _ucp16_tables


def _find_compiler() -> str | None:
    global _compiler_checked, _compiler_path
    if not _compiler_checked:
        _compiler_path = shutil.which("gcc") or shutil.which("cc")
        _compiler_checked = True
    return _compiler_path


def is_compiler_available() -> bool:
    """Whether a local C compiler (``gcc`` or ``cc``) is present for process-private native compilation."""
    return _find_compiler() is not None


def _configure_pq_lib_signatures(lib: ctypes.CDLL) -> None:
    lib.unpack_plain_pages_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.unpack_plain_pages_mt.restype = ctypes.c_int64

    lib.unpack_single_plain_page.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.unpack_single_plain_page.restype = ctypes.c_int64


def _configure_bpe_lib_signatures(lib: ctypes.CDLL) -> None:
    lib.bpe_load_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.bpe_load_json.restype = ctypes.c_void_p

    lib.bpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.bpe_vocab_size.restype = ctypes.c_uint32

    lib.bpe_lookup_vocab.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.bpe_lookup_vocab.restype = ctypes.c_uint32

    lib.bpe_free.argtypes = [ctypes.c_void_p]
    lib.bpe_free.restype = None

    lib.chunked_tok_free.argtypes = [ctypes.c_void_p]
    lib.chunked_tok_free.restype = None

    lib.bpe_encode_multi_chunk_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_encode_multi_chunk_mt.restype = ctypes.c_void_p

    lib.bpe_encode_chunked_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_encode_chunked_mt.restype = ctypes.c_void_p

    lib.fused_bfd_free.argtypes = [ctypes.c_void_p]
    lib.fused_bfd_free.restype = None

    lib.bpe_encode_and_pack_bfd_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_encode_and_pack_bfd_mt.restype = ctypes.c_void_p

    lib.bpe_pages_to_bfd_ipc_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_pages_to_bfd_ipc_mt.restype = ctypes.c_int


def _build_pq_unpack_worker() -> None:
    global _pq_ready, _pq_instance
    compiler = _find_compiler()
    if compiler is None:
        with _pq_lock:
            _pq_ready = True
        return
    tmpdir: str | None = None
    try:
        tmpdir = tempfile.mkdtemp(prefix="halo_native_pq_")
        atexit.register(shutil.rmtree, tmpdir, True)
        src_path = os.path.join(tmpdir, "pq_unpack.c")
        so_path = os.path.join(tmpdir, "pq_unpack.so")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(_C_PQ_UNPACK_SOURCE)
        subprocess.run(
            [
                compiler,
                "-std=c99",
                "-O1",
                "-fvisibility=hidden",
                "-pipe",
                "-shared",
                "-fPIC",
                "-pthread",
                src_path,
                "-o",
                so_path,
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        lib = ctypes.CDLL(so_path)
        _configure_pq_lib_signatures(lib)
        with _pq_lock:
            _pq_instance = lib
            _pq_ready = True
    except Exception:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
        with _pq_lock:
            _pq_instance = None
            _pq_ready = True


def _build_bpe_worker() -> None:
    global _bpe_ready, _bpe_instance
    compiler = _find_compiler()
    if compiler is None:
        with _bpe_lock:
            _bpe_ready = True
        return
    tmpdir: str | None = None
    try:
        tmpdir = tempfile.mkdtemp(prefix="halo_native_bpe_")
        atexit.register(shutil.rmtree, tmpdir, True)
        with open(os.path.join(tmpdir, "bpe_common.h"), "w", encoding="utf-8") as fh:
            fh.write(_C_BPE_COMMON_H)
        units = (
            ("bpe_load", _C_BPE_LOAD_SOURCE, ("-O1",)),
            ("bpe_tok_hot", _C_BPE_TOK_HOT_SOURCE, ("-O2", "-march=native")),
            ("bpe_miss", _C_BPE_MISS_SOURCE, ("-O2", "-march=native")),
            ("bpe_tok_cold", _C_BPE_TOK_COLD_SOURCE, ("-O1",)),
            ("bpe_bfd", _C_BPE_BFD_SOURCE, ("-O1",)),
            ("bpe_ipc", _C_BPE_IPC_SOURCE, ("-O1",)),
        )
        compile_cmds: list[list[str]] = []
        obj_paths: list[str] = []
        for stem, source, opt_flags in units:
            src_path = os.path.join(tmpdir, f"{stem}.c")
            obj_path = os.path.join(tmpdir, f"{stem}.o")
            with open(src_path, "w", encoding="utf-8") as fh:
                fh.write(source)
            compile_cmds.append(
                [
                    compiler,
                    "-std=c99",
                    *opt_flags,
                    "-fvisibility=hidden",
                    "-pipe",
                    "-c",
                    "-fPIC",
                    "-pthread",
                    src_path,
                    "-o",
                    obj_path,
                ]
            )
            obj_paths.append(obj_path)

        # Compile all 4 tiny translation units in parallel across CPU cores so wall time tracks the single hottest TU.
        with ThreadPoolExecutor(max_workers=len(compile_cmds)) as pool:
            futures = [
                pool.submit(subprocess.run, cmd, check=True, capture_output=True, timeout=30) for cmd in compile_cmds
            ]
            for fut in futures:
                fut.result()

        so_path = os.path.join(tmpdir, "bpe_engine.so")
        subprocess.run(
            [compiler, "-shared", "-pthread", *obj_paths, "-o", so_path],
            check=True,
            capture_output=True,
            timeout=30,
        )
        lib = ctypes.CDLL(so_path)
        _configure_bpe_lib_signatures(lib)
        with _bpe_lock:
            _bpe_instance = lib
            _bpe_ready = True
    except Exception:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
        with _bpe_lock:
            _bpe_instance = None
            _bpe_ready = True


def ensure_pq_unpack_lib_async() -> None:
    """Start process-local compilation of the lightweight Parquet unpacker shared library (non-blocking)."""
    global _pq_build_thread
    if _pq_ready or not is_compiler_available():
        return
    with _pq_lock:
        if _pq_ready or _pq_build_thread is not None:
            return
        thread = threading.Thread(target=_build_pq_unpack_worker, name="halo-native-pq-build", daemon=True)
        _pq_build_thread = thread
        thread.start()


def peek_pq_unpack_lib() -> ctypes.CDLL | None:
    """Non-blocking read of the Parquet unpacker library handle; returns ``None`` if still compiling or unavailable."""
    return _pq_instance if _pq_ready else None


def get_pq_unpack_lib() -> ctypes.CDLL | None:
    """Return the compiled Parquet unpacker library handle, waiting only for its tiny build; ``None`` on failure."""
    if not _pq_ready:
        ensure_pq_unpack_lib_async()
        with _pq_lock:
            thread = _pq_build_thread
        if thread is not None:
            thread.join()
    return _pq_instance


def ensure_bpe_lib_async() -> None:
    """Start parallel 4-TU process-local compilation of the BPE + BFD shared library (non-blocking)."""
    global _bpe_build_thread
    if _bpe_ready or not is_compiler_available():
        return
    with _bpe_lock:
        if _bpe_ready or _bpe_build_thread is not None:
            return
        thread = threading.Thread(target=_build_bpe_worker, name="halo-native-bpe-build", daemon=True)
        _bpe_build_thread = thread
        thread.start()


def get_bpe_lib() -> ctypes.CDLL | None:
    """Return the compiled BPE + BFD library handle, waiting for any in-flight build; ``None`` on failure."""
    if not _bpe_ready:
        ensure_bpe_lib_async()
        with _bpe_lock:
            thread = _bpe_build_thread
        if thread is not None:
            thread.join()
    return _bpe_instance


def ensure_native_lib_async() -> None:
    """Start both Parquet unpacker and parallel BPE + BFD builds concurrently (non-blocking)."""
    ensure_pq_unpack_lib_async()
    ensure_bpe_lib_async()


def get_native_lib() -> ctypes.CDLL | None:
    """Return the compiled BPE + BFD library handle (backwards-compatible alias for :func:`get_bpe_lib`)."""
    return get_bpe_lib()


def unpack_single_parquet_plain_page_native(
    raw_buf: pa.Buffer,
    n_vals: int,
    *,
    has_def_levels: bool,
    is_large: bool,
    lib: ctypes.CDLL | None = None,
) -> pa.Array | None:
    """Unpack one L2/L3-hot decompressed Parquet PLAIN string page directly into an Arrow array; ``None`` on error."""
    if lib is None:
        lib = get_pq_unpack_lib()
        if lib is None:
            return None
    uncomp = len(raw_buf)
    off_width = 8 if is_large else 4
    offs_buf = pa.allocate_buffer((n_vals + 1) * off_width)
    data_cap = max(1, uncomp - 4 * n_vals)
    data_buf = pa.allocate_buffer(data_cap)
    written = int(
        lib.unpack_single_plain_page(
            ctypes.c_void_p(raw_buf.address),
            ctypes.c_uint32(uncomp),
            ctypes.c_uint32(n_vals),
            ctypes.c_int(1 if has_def_levels else 0),
            ctypes.c_int(1 if is_large else 0),
            ctypes.c_void_p(data_buf.address),
            ctypes.c_int64(data_cap),
            ctypes.c_void_p(offs_buf.address),
        )
    )
    if written < 0:
        return None
    arrow_type = pa.large_string() if is_large else pa.string()
    return pa.Array.from_buffers(arrow_type, n_vals, [None, offs_buf, data_buf.slice(0, written)])


def unpack_parquet_plain_pages_native(
    raw_plain: Sequence[pa.Buffer],
    n_vals_list: Sequence[int],
    *,
    has_def_levels: bool,
    is_large: bool,
    init_row: int,
    init_byte: int,
    out_data: np.ndarray,
    out_offs: np.ndarray,
    num_threads: int,
) -> int | None:
    """Unpack decompressed Parquet PLAIN string pages in parallel C99 threads; returns total written bytes or ``None``."""
    lib = get_pq_unpack_lib()
    if lib is None:
        return None
    n_pages = len(raw_plain)
    if n_pages == 0:
        return init_byte
    if len(n_vals_list) != n_pages:
        return None
    ptrs = (ctypes.c_void_p * n_pages)(*(buf.address for buf in raw_plain))
    lens = (ctypes.c_uint32 * n_pages)(*(len(buf) for buf in raw_plain))
    nvals = (ctypes.c_uint32 * n_pages)(*(int(v) for v in n_vals_list))
    written = int(
        lib.unpack_plain_pages_mt(
            ptrs,
            lens,
            nvals,
            ctypes.c_int(n_pages),
            ctypes.c_int(1 if has_def_levels else 0),
            ctypes.c_int(1 if is_large else 0),
            ctypes.c_int64(init_row),
            ctypes.c_int64(init_byte),
            ctypes.c_int64(len(out_data)),
            ctypes.c_void_p(out_data.ctypes.data),
            ctypes.c_void_p(out_offs.ctypes.data),
            ctypes.c_int(max(1, min(num_threads, _MAX_NATIVE_THREADS))),
        )
    )
    return written if written >= init_byte else None


def _parse_tokenizer_json_layout(
    tok_raw: bytes,
) -> tuple[dict[str, Any], int, int, int, int, int] | None:
    """Strictly parse a ``tokenizer.json`` header and locate ``vocab`` / ``merges`` byte spans without full JSON parse."""
    m_idx = tok_raw.find(b'"model"')
    if m_idx < 0:
        return None
    v_idx = tok_raw.find(b'"vocab"', m_idx)
    if v_idx < 0:
        return None
    v_open = tok_raw.find(b"{", v_idx + 7)
    if v_open < 0:
        return None
    me_idx = tok_raw.find(b'"merges"', v_open + 1)
    if me_idx < 0:
        return None
    v_close = tok_raw.rfind(b"}", v_open + 1, me_idx)
    if v_close < 0:
        return None
    between = tok_raw[v_close + 1 : me_idx].strip()
    if between != b",":
        return None
    me_open = tok_raw.find(b"[", me_idx + 8)
    if me_open < 0:
        return None
    me_close = tok_raw.rfind(b"]")
    if me_close <= me_open:
        return None
    # Confirm nothing follows "merges" inside "model" or at the top level.
    tail = b"".join(tok_raw[me_close + 1 :].split())
    if tail != b"}}":
        return None

    header_bytes = tok_raw[:v_idx].rstrip().rstrip(b",") + b"}}"
    try:
        hdr = json.loads(header_bytes)
    except Exception:
        return None
    if not isinstance(hdr, dict):
        return None

    first_non_ws = me_open + 1
    while first_non_ws < me_close and tok_raw[first_non_ws] in b" \t\r\n":
        first_non_ws += 1
    merges_is_array = 1 if (first_non_ws < me_close and tok_raw[first_non_ws] == ord("[")) else 0
    return hdr, v_open + 1, v_close, me_open + 1, me_close, merges_is_array


def _validate_native_bpe_header(hdr: dict[str, Any]) -> tuple[list[tuple[bytes, int]], dict[str, int], bool] | None:
    """Confirm ``hdr`` matches the exact BPE + Tekken v15 + ByteLevel contract supported by the native C99 engine."""
    if hdr.get("version") != "1.0":
        return None
    if hdr.get("truncation") is not None or hdr.get("padding") is not None or hdr.get("normalizer") is not None:
        return None

    pt = hdr.get("pre_tokenizer")
    if not isinstance(pt, dict) or pt.get("type") != "Sequence":
        return None
    pts = pt.get("pretokenizers")
    if not isinstance(pts, list) or len(pts) != 2:
        return None
    pt0, pt1 = pts
    if not isinstance(pt0, dict) or not isinstance(pt1, dict):
        return None
    if (
        pt0.get("type") != "Split"
        or pt0.get("pattern") != {"Regex": TEKKEN_V15_PATTERN}
        or pt0.get("behavior") != "Isolated"
        or pt0.get("invert") is not False
    ):
        return None
    if pt1.get("type") != "ByteLevel" or pt1.get("add_prefix_space") is not False or pt1.get("use_regex") is not False:
        return None

    model = hdr.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if (
        model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or bool(model.get("fuse_unk", False))
        or bool(model.get("byte_fallback", False))
    ):
        return None
    ignore_merges = bool(model.get("ignore_merges", False))

    added_raw = hdr.get("added_tokens")
    if not isinstance(added_raw, list):
        return None
    added_items: list[tuple[bytes, int]] = []
    added_map: dict[str, int] = {}
    for entry in added_raw:
        if not isinstance(entry, dict):
            return None
        tid = entry.get("id")
        content = entry.get("content")
        if (
            not isinstance(tid, int)
            or isinstance(tid, bool)
            or tid < 0
            or tid > _INT32_MAX
            or not isinstance(content, str)
            or not content
            or content in added_map
        ):
            return None
        if (
            bool(entry.get("single_word", False))
            or bool(entry.get("lstrip", False))
            or bool(entry.get("rstrip", False))
            or bool(entry.get("normalized", False))
        ):
            return None
        added_map[content] = tid
        added_items.append((content.encode("utf-8"), tid))
    return added_items, added_map, ignore_merges


def is_native_bpe_eligible_json(tok_json_path: str) -> bool:
    """Fast (~0.5 ms) structural header check determining whether ``tok_json_path`` qualifies for native C99 BPE."""
    if not isinstance(tok_json_path, str) or not os.path.isfile(tok_json_path):
        return False
    try:
        file_size = os.path.getsize(tok_json_path)
        if file_size <= 0:
            return False
        with open(tok_json_path, "rb") as fh:
            # Header precedes "vocab" (typically < 128 KiB even with 1,000 added tokens).
            head = fh.read(min(file_size, 512 << 10))
            v_idx = head.find(b'"vocab"')
            if v_idx < 0:
                return False
            fh.seek(max(0, file_size - 64))
            tail = fh.read(64)
        if b"".join(tail.split())[-3:] != b"]}}":
            return False
        header_bytes = head[:v_idx].rstrip().rstrip(b",") + b"}}"
        hdr = json.loads(header_bytes)
        return isinstance(hdr, dict) and _validate_native_bpe_header(hdr) is not None
    except Exception:
        return False


class _NativeBufferOwner:
    """Ref-counted owner passed to ``pa.foreign_buffer(..., base=owner)`` so C memory frees only after Arrow drops it."""

    __slots__ = ("_lib", "_free_fn", "_c_void_p", "_handle")

    def __init__(self, lib: ctypes.CDLL, free_fn: Any, handle: int) -> None:
        self._lib = lib
        self._free_fn = free_fn
        self._c_void_p = ctypes.c_void_p
        self._handle = handle

    def __del__(self) -> None:
        handle = self._handle
        if handle:
            self._handle = 0
            # Avoid module globals (e.g. contextlib) which may be None during interpreter shutdown.
            try:  # noqa: SIM105
                self._free_fn(self._c_void_p(handle))
            except Exception:
                pass


class NativeBpeModel:
    """Owned handle to a loaded native C99 byte-level BPE model with exact vocab metadata."""

    __slots__ = ("_lib", "_free_fn", "_c_void_p", "_handle", "vocab_size", "eos_id", "backend_hash")

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        *,
        vocab_size: int,
        eos_id: int | None,
        backend_hash: str,
    ) -> None:
        self._lib = lib
        self._free_fn = lib.bpe_free
        self._c_void_p = ctypes.c_void_p
        self._handle = handle
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.backend_hash = backend_hash

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def lib(self) -> ctypes.CDLL:
        return self._lib

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = 0
            # Avoid module globals (e.g. contextlib) which may be None during interpreter shutdown.
            try:  # noqa: SIM105
                self._free_fn(self._c_void_p(handle))
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


def _hash_bytes_16(raw: bytes) -> str:
    if xxhash is not None:
        return xxhash.xxh3_128(raw).hexdigest()[:16]
    return hashlib.sha256(raw).hexdigest()[:16]


def try_load_native_bpe(
    tok_json_path: str,
    *,
    eos_token: str | None,
    specials: Sequence[str],
    num_proc: int,
) -> NativeBpeModel | None:
    """Strictly validate and parallel-load ``tok_json_path`` into the native C99 BPE engine; ``None`` on any mismatch."""
    if not is_compiler_available() or not isinstance(tok_json_path, str) or not os.path.isfile(tok_json_path):
        return None
    ensure_bpe_lib_async()
    try:
        with open(tok_json_path, "rb") as fh:
            tok_raw = fh.read()
    except OSError:
        return None

    layout = _parse_tokenizer_json_layout(tok_raw)
    if layout is None:
        return None
    hdr, v_start, v_end, m_start, m_end, merges_is_array = layout
    validated = _validate_native_bpe_header(hdr)
    if validated is None:
        return None
    added_items, added_map, ignore_merges = validated

    # Every special token configured on the HF tokenizer wrapper must already be present in tokenizer.json.
    for sp in specials:
        if sp not in added_map:
            return None

    n_added = len(added_items)
    added_bytes = [b for b, _ in added_items]
    a_ptrs = (ctypes.c_char_p * n_added)(*added_bytes) if n_added else None
    a_lens = (ctypes.c_int32 * n_added)(*(len(b) for b in added_bytes)) if n_added else None
    a_ids = (ctypes.c_int32 * n_added)(*(tid for _, tid in added_items)) if n_added else None
    ucp_s1, ucp_s2 = _get_ucp16_tables()
    backend_hash = _hash_bytes_16(tok_raw)

    # Wait for the parallel 4-TU BPE shared library only after Python file read, validation, and hashing finish.
    lib = get_bpe_lib()
    if lib is None:
        return None

    handle = lib.bpe_load_json(
        ctypes.c_char_p(tok_raw),
        ctypes.c_size_t(v_start),
        ctypes.c_size_t(v_end),
        ctypes.c_size_t(m_start),
        ctypes.c_size_t(m_end),
        ctypes.c_int(merges_is_array),
        a_ptrs,
        a_lens,
        a_ids,
        ctypes.c_int(n_added),
        ctypes.c_int(1 if ignore_merges else 0),
        ctypes.c_char_p(ucp_s1),
        ctypes.c_char_p(ucp_s2),
        ctypes.c_size_t(len(ucp_s2)),
        ctypes.c_int(max(1, min(num_proc, 16))),
    )
    if not handle:
        return None

    vocab_size = int(lib.bpe_vocab_size(ctypes.c_void_p(handle)))
    eos_id: int | None = None
    if isinstance(eos_token, str):
        if eos_token in added_map:
            eos_id = added_map[eos_token]
        else:
            eos_raw = eos_token.encode("utf-8")
            looked = int(lib.bpe_lookup_vocab(ctypes.c_void_p(handle), ctypes.c_char_p(eos_raw), len(eos_raw)))
            if looked == _UINT32_MAX:
                lib.bpe_free(ctypes.c_void_p(handle))
                return None
            eos_id = looked

    if vocab_size > _INT32_MAX or (eos_id is not None and not (0 <= eos_id <= _INT32_MAX)):
        lib.bpe_free(ctypes.c_void_p(handle))
        return None

    return NativeBpeModel(
        lib,
        handle,
        vocab_size=vocab_size,
        eos_id=eos_id,
        backend_hash=backend_hash,
    )


def _arrow_string_array_views(arr: pa.Array) -> tuple[np.ndarray, np.ndarray, bool]:
    """Zero-copy ``(data_u8, offs_slice, is_large)`` views over a non-null Arrow ``string``/``large_string`` array."""
    is_large = pa.types.is_large_string(arr.type)
    off_dtype = np.int64 if is_large else np.int32
    offs_full = np.frombuffer(arr.buffers()[1], dtype=off_dtype)
    offs_slice = offs_full[arr.offset : arr.offset + len(arr) + 1]
    raw_buf = arr.buffers()[2]
    data_u8 = np.frombuffer(raw_buf, dtype=np.uint8) if raw_buf is not None else np.empty(0, dtype=np.uint8)
    return data_u8, offs_slice, is_large


def encode_native_bpe_chunks(
    model: NativeBpeModel,
    valid_chunks: Sequence[pa.Array],
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    num_proc: int,
) -> list[pa.Array] | None:
    """Zero-copy parallel C99 BPE encoding of all Arrow string chunks in one thread-pool call; ``None`` on error."""
    non_empty = [arr for arr in valid_chunks if len(arr) > 0]
    if not non_empty:
        return []
    lib = model.lib
    handle = model.handle
    if not handle:
        return None
    n_threads = max(1, min(num_proc, _MAX_NATIVE_THREADS))
    eos_u32 = int(eos_id) if (add_eos and eos_id is not None) else 0
    cap_u32 = max(0, int(cap)) if truncate else 0

    views = [_arrow_string_array_views(arr) for arr in non_empty]
    n_in = len(views)
    in_data = (ctypes.c_void_p * n_in)(*(d.ctypes.data for d, _, _ in views))
    in_dlens = (ctypes.c_int64 * n_in)(*(len(d) for d, _, _ in views))
    in_offs = (ctypes.c_void_p * n_in)(*(o.ctypes.data for _, o, _ in views))
    in_large = (ctypes.c_int * n_in)(*(1 if lg else 0 for _, _, lg in views))
    in_nrows = (ctypes.c_int64 * n_in)(*(len(arr) for arr in non_empty))

    n_c = ctypes.c_int(0)
    c_rows = (ctypes.c_int64 * _MAX_ENCODE_TASKS)()
    c_toks = (ctypes.c_int64 * _MAX_ENCODE_TASKS)()
    c_offs = (ctypes.c_void_p * _MAX_ENCODE_TASKS)()
    c_vals = (ctypes.c_void_p * _MAX_ENCODE_TASKS)()

    res_handle = lib.bpe_encode_multi_chunk_mt(
        ctypes.c_void_p(handle),
        in_data,
        in_dlens,
        in_offs,
        in_large,
        in_nrows,
        ctypes.c_int(n_in),
        ctypes.c_int(1 if add_eos else 0),
        ctypes.c_uint32(eos_u32),
        ctypes.c_int(1 if truncate else 0),
        ctypes.c_uint32(cap_u32),
        ctypes.c_int(n_threads),
        ctypes.byref(n_c),
        c_rows,
        c_toks,
        c_offs,
        c_vals,
    )
    if not res_handle:
        return None

    owner = _NativeBufferOwner(lib, lib.chunked_tok_free, res_handle)
    list_type = pa.list_(pa.int32())
    out_chunks: list[pa.Array] = []
    for i in range(n_c.value):
        nr = int(c_rows[i])
        nt = int(c_toks[i])
        if nr <= 0:
            continue
        obuf = pa.foreign_buffer(c_offs[i], (nr + 1) * 4, base=owner)
        vbuf = pa.foreign_buffer(c_vals[i], nt * 4, base=owner) if nt > 0 else pa.allocate_buffer(0)
        val_arr = pa.Array.from_buffers(pa.int32(), nt, [None, vbuf])
        out_chunks.append(pa.Array.from_buffers(list_type, nr, [None, obuf], children=[val_arr]))
    return out_chunks


def encode_and_pack_bfd_native(
    model: NativeBpeModel,
    valid_chunks: Sequence[pa.Array],
    *,
    seq_length: int,
    batch_rows: int,
    eos_id: int | None,
    add_eos: bool,
    num_proc: int,
) -> tuple[pa.Table, int] | None:
    """Fused zero-copy parallel C99 BPE (with early-stop at ``seq_length``) + exact TRL FIFO BFD packing."""
    if not valid_chunks:
        empty_tbl = pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([], type=pa.list_(pa.int32())),
            }
        )
        return empty_tbl, 0
    lib = model.lib
    handle = model.handle
    if not handle or seq_length <= 0 or batch_rows <= 0:
        return None

    arr = valid_chunks[0] if len(valid_chunks) == 1 else pa.concat_arrays(list(valid_chunks))
    n_docs = len(arr)
    if n_docs == 0:
        empty_tbl = pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([], type=pa.list_(pa.int32())),
            }
        )
        return empty_tbl, 0

    data_u8, offs_slice, is_large = _arrow_string_array_views(arr)
    n_batches = (n_docs + batch_rows - 1) // batch_rows
    n_threads = max(1, min(num_proc, _MAX_NATIVE_THREADS, n_batches))
    eos_u32 = int(eos_id) if (add_eos and eos_id is not None) else 0

    out_nb = ctypes.c_int(0)
    b_bins = (ctypes.c_int64 * n_batches)()
    b_toks = (ctypes.c_int64 * n_batches)()
    b_seqs = (ctypes.c_int64 * n_batches)()
    b_ids = (ctypes.c_void_p * n_batches)()
    b_ro = (ctypes.c_void_p * n_batches)()
    b_sl = (ctypes.c_void_p * n_batches)()
    b_so = (ctypes.c_void_p * n_batches)()

    res_handle = lib.bpe_encode_and_pack_bfd_mt(
        ctypes.c_void_p(handle),
        ctypes.c_void_p(data_u8.ctypes.data),
        ctypes.c_int64(len(data_u8)),
        ctypes.c_void_p(offs_slice.ctypes.data),
        ctypes.c_int(1 if is_large else 0),
        ctypes.c_int64(n_docs),
        ctypes.c_int32(seq_length),
        ctypes.c_int32(batch_rows),
        ctypes.c_int(1 if add_eos else 0),
        ctypes.c_uint32(eos_u32),
        ctypes.c_int(n_threads),
        ctypes.byref(out_nb),
        b_bins,
        b_toks,
        b_seqs,
        b_ids,
        b_ro,
        b_sl,
        b_so,
    )
    if not res_handle:
        return None

    owner = _NativeBufferOwner(lib, lib.fused_bfd_free, res_handle)
    list_i32 = pa.list_(pa.int32())
    id_chunks: list[pa.Array] = []
    sl_chunks: list[pa.Array] = []
    kept_docs = 0
    for i in range(out_nb.value):
        nb = int(b_bins[i])
        nt = int(b_toks[i])
        ns = int(b_seqs[i])
        kept_docs += ns
        if nb <= 0:
            continue
        id_vals = pa.Array.from_buffers(
            pa.int32(),
            nt,
            [None, pa.foreign_buffer(b_ids[i], nt * 4, base=owner) if nt > 0 else pa.allocate_buffer(0)],
        )
        id_chunks.append(
            pa.Array.from_buffers(
                list_i32, nb, [None, pa.foreign_buffer(b_ro[i], (nb + 1) * 4, base=owner)], children=[id_vals]
            )
        )
        sl_vals = pa.Array.from_buffers(
            pa.int32(),
            ns,
            [None, pa.foreign_buffer(b_sl[i], ns * 4, base=owner) if ns > 0 else pa.allocate_buffer(0)],
        )
        sl_chunks.append(
            pa.Array.from_buffers(
                list_i32, nb, [None, pa.foreign_buffer(b_so[i], (nb + 1) * 4, base=owner)], children=[sl_vals]
            )
        )

    if not id_chunks:
        table = pa.table({"input_ids": pa.array([], type=list_i32), "seq_lengths": pa.array([], type=list_i32)})
    else:
        table = pa.table({"input_ids": pa.chunked_array(id_chunks), "seq_lengths": pa.chunked_array(sl_chunks)})
    return table, kept_docs


def build_2list_i32_ipc_templates(schema: pa.Schema) -> tuple[bytes, bytes] | None:
    """Serialize exact Arrow IPC stream Schema header + verified 280-byte 2-column ``list<int32>`` RecordBatch template."""
    try:
        sink0 = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink0, schema):
            pass
        empty_ipc = sink0.getvalue().to_pybytes()
        if len(empty_ipc) < 16 or empty_ipc[-8:] != b"\xff\xff\xff\xff\x00\x00\x00\x00":
            return None
        schema_hdr = empty_ipc[:-8]

        probe_tbl = pa.table(
            {
                "input_ids": pa.array([[10, 20, 30], [40, 50]], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([[3], [1, 1]], type=pa.list_(pa.int32())),
            },
            schema=schema,
        )
        sink1 = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink1, schema) as writer:
            writer.write_batch(probe_tbl.to_batches()[0])
        one_ipc = sink1.getvalue().to_pybytes()
        rb = one_ipc[len(schema_hdr) : -8]
        if len(rb) < 288:
            return None
        cont, mlen = struct.unpack_from("<II", rb, 0)
        if cont != 0xFFFFFFFF or mlen != 280:
            return None
        rb_tmpl = rb[8:288]
        # Verify exact FlatBuffers field offsets match our C99 writer before accepting this PyArrow version's template.
        if (
            struct.unpack_from("<q", rb_tmpl, 32)[0] != 72
            or struct.unpack_from("<q", rb_tmpl, 64)[0] != 2
            or struct.unpack_from("<qq", rb_tmpl, 96) != (0, 12)
            or struct.unpack_from("<qq", rb_tmpl, 128) != (16, 20)
            or struct.unpack_from("<qq", rb_tmpl, 160) != (40, 12)
            or struct.unpack_from("<qq", rb_tmpl, 192) != (56, 12)
            or struct.unpack_from("<qq", rb_tmpl, 216) != (2, 0)
            or struct.unpack_from("<qq", rb_tmpl, 232) != (5, 0)
            or struct.unpack_from("<qq", rb_tmpl, 248) != (2, 0)
            or struct.unpack_from("<qq", rb_tmpl, 264) != (3, 0)
        ):
            return None
        return schema_hdr, rb_tmpl
    except Exception:
        return None


def stream_decompressed_pages_bfd_to_ipc_native(
    model: NativeBpeModel,
    *,
    raw_plain: Sequence[pa.Buffer],
    n_vals_list: Sequence[int],
    has_def_levels: bool,
    dict_arr: pa.Array | None,
    n_docs: int,
    seq_length: int,
    batch_rows: int,
    eos_id: int | None,
    add_eos: bool,
    num_proc: int,
    out_dir: str,
    schema_hdr: bytes,
    rb_tmpl: bytes,
    page_sizes: Sequence[int] = (),
    page_acquire: Callable[[int], int | None] | None = None,
    page_release: Callable[[int], None] | None = None,
    decode_workers: int = 0,
) -> tuple[int, int, list[str]] | None:
    """Dynamic work-stealing BPE + exact FIFO BFD + incremental ``writev`` Arrow IPC over decompressed PLAIN pages."""
    if not model.handle or n_docs <= 0 or seq_length <= 0 or batch_rows <= 0:
        return None
    lengths = page_sizes if page_acquire is not None else [len(buf) for buf in raw_plain]
    n_pages = len(lengths)
    if len(n_vals_list) != n_pages or (page_acquire is None) != (page_release is None):
        return None

    c_acquire = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(page_acquire) if page_acquire is not None else None
    c_release = ctypes.CFUNCTYPE(None, ctypes.c_int)(page_release) if page_release is not None else None
    c_ptrs = (ctypes.c_void_p * n_pages)(*(buf.address for buf in raw_plain)) if raw_plain else None
    c_lens = (ctypes.c_uint32 * n_pages)(*lengths) if n_pages else None
    c_nvals = (ctypes.c_uint32 * max(1, n_pages))(*(int(v) for v in n_vals_list)) if n_pages else None

    dict_data_ptr = ctypes.c_void_p(0)
    dict_data_len = 0
    dict_offs_ptr = ctypes.c_void_p(0)
    dict_is_large = 0
    dict_rows = 0
    _keep_alive: tuple[Any, ...] = ()
    if dict_arr is not None and len(dict_arr) > 0:
        d_u8, d_offs, d_large = _arrow_string_array_views(dict_arr)
        _keep_alive = (d_u8, d_offs)
        dict_data_ptr = ctypes.c_void_p(d_u8.ctypes.data)
        dict_data_len = len(d_u8)
        dict_offs_ptr = ctypes.c_void_p(d_offs.ctypes.data)
        dict_is_large = 1 if d_large else 0
        dict_rows = len(dict_arr)

    eos_u32 = int(eos_id) if (add_eos and eos_id is not None) else 0
    n_threads = max(1, min(num_proc, _MAX_NATIVE_THREADS))
    out_n_shards = ctypes.c_int(0)
    out_bins = (ctypes.c_int64 * 16)()
    out_kept = (ctypes.c_int64 * 16)()

    rc = int(
        model.lib.bpe_pages_to_bfd_ipc_mt(
            ctypes.c_void_p(model.handle),
            c_ptrs,
            c_lens,
            c_nvals,
            ctypes.c_int(n_pages),
            ctypes.c_int(1 if has_def_levels else 0),
            dict_data_ptr,
            ctypes.c_int64(dict_data_len),
            dict_offs_ptr,
            ctypes.c_int(dict_is_large),
            ctypes.c_int64(dict_rows),
            ctypes.c_int64(n_docs),
            ctypes.c_int32(seq_length),
            ctypes.c_int32(batch_rows),
            ctypes.c_int(1 if add_eos else 0),
            ctypes.c_uint32(eos_u32),
            ctypes.c_int(n_threads),
            ctypes.c_int(decode_workers),
            c_acquire,
            c_release,
            ctypes.c_char_p(os.fsencode(out_dir)),
            ctypes.c_char_p(schema_hdr),
            ctypes.c_size_t(len(schema_hdr)),
            ctypes.c_char_p(rb_tmpl),
            ctypes.c_size_t(len(rb_tmpl)),
            ctypes.byref(out_n_shards),
            out_bins,
            out_kept,
        )
    )
    del _keep_alive
    if rc != 0 or out_n_shards.value <= 0:
        return None

    n_shards = out_n_shards.value
    total_bins = 0
    total_kept = 0
    shard_files: list[str] = []
    for idx in range(n_shards):
        fname = f"data-{idx:05d}-of-{n_shards:05d}.arrow"
        nb = int(out_bins[idx])
        nk = int(out_kept[idx])
        total_bins += nb
        total_kept += nk
        if nb > 0:
            shard_files.append(fname)
        else:
            fpath = os.path.join(out_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)
    return total_bins, total_kept, shard_files
