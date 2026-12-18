// tests/test_ml5_kernels.c - the Mistral Large 5 kernels of each GPU backend (tests/kernel_backend.h, kt_ml5_*) against
// the C operations of nslm/ml5_ops.h (plan nemochonk-nano, gate ND), at the tiny model's sizes and the real model's.
// A call that returns 1 is not in the backend: the case is reported, not failed.  Exit 77 without a GPU.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernel_backend.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static unsigned g_seed = 11;
static float frand(float lo, float hi) { g_seed = g_seed * 1103515245u + 12345u; return lo + (hi - lo) * (float) ((g_seed >> 8) & 0xFFFF) / 65536.0f; }
static float* rnd(size_t n, float lo, float hi) {
    float* v = (float*) malloc(sizeof(float) * (n ? n : 1));
    for (size_t i = 0; i < n; ++i) v[i] = frand(lo, hi);
    return v;
}
static float* fdup(const float* v, size_t n) { float* d = (float*) malloc(sizeof(float) * (n ? n : 1)); memcpy(d, v, sizeof(float) * n); return d; }
static double rel(const float* a, const float* b, size_t n) {   // the largest difference over the largest reference value
    double d = 0, m = 1e-30;
    for (size_t i = 0; i < n; ++i) { d = fmax(d, fabs((double) a[i] - b[i])); m = fmax(m, fabs((double) b[i])); }
    return d / m;
}
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t) (u >> 16); }
static float bf2f(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }
#define SKIP(rc, what) do { if ((rc) == 1) { printf("  %s: not on %s\n", what, kt_name()); return; } } while (0)

static Ml5Cfg cfg(int tiny) {   // the sizes of tests/data/ml5_tiny, or of NemoChonk-Nano-95B-A7B-Preview
    Ml5Cfg c;
    memset(&c, 0, sizeof c);
    c.eps = 1e-5f; c.streams = 3; c.max_forget = 0.1f; c.ix_eps = 1e-6f;
    if (tiny) {
        c.d = 64; c.n_head = 4; c.n_kv = 1; c.head_dim = 16; c.g_heads = 2; c.g_dk = 16; c.g_dv = 8; c.g_conv = 4; c.g_hh = 3;
        c.n_exp = 8; c.top_k = 3; c.routed_scale = 3.16f; c.clamp = 2.0f; c.ix_topk = 6; c.ix_heads = 2; c.ix_dim = 16;
    } else {
        c.d = 3072; c.n_head = 16; c.n_kv = 1; c.head_dim = 256; c.g_heads = 24; c.g_dk = 128; c.g_dv = 64; c.g_conv = 4; c.g_hh = 3;
        c.n_exp = 512; c.top_k = 10; c.routed_scale = 3.16f; c.clamp = 16.0f; c.ix_topk = 2048; c.ix_heads = 4; c.ix_dim = 128;
    }
    return c;
}

// T tokens of GDP from one GEMM's columns: raw, z, a, b side by side in rows of ld floats (and a gap of 5)
static void gdp_case(int tiny, int T) {
    const Ml5Cfg c = cfg(tiny);
    const int C = ml5_cfg_gdp_conv(&c), H = c.g_heads, hd = H * c.g_dv, ld = C + hd + H + H * c.g_hh + 5;
    const size_t nc = ml5_gdp_conv_len(&c), ns = ml5_gdp_state_len(&c);
    float *cw = rnd((size_t) C * c.g_conv, -0.5f, 0.5f), *al = rnd((size_t) H, 0, 2.7f), *dt = rnd((size_t) H, -1, 1), *nw = rnd((size_t) hd, 0.5f, 1.5f);
    const Ml5GdpW w = {cw, al, dt, nw};
    float* rows = rnd((size_t) ld * T, -2, 2);
    float *conv = rnd(nc, -1, 1), *S = rnd(ns, -0.3f, 0.3f), *y = rnd((size_t) hd * T, 0, 0), *y_k = rnd((size_t) hd * T, 0, 0);
    float *conv_k = fdup(conv, nc), *S_k = fdup(S, ns);
    for (int t = 0; t < T; ++t) {
        const float* r = rows + (size_t) ld * t;
        ml5_gdp_token(&c, &w, r, r + C, r + C + hd, r + C + hd + H, conv, S, y + (size_t) hd * t);
    }
    const int rc = kt_ml5_gdp(&c, &w, rows, rows + C, rows + C + hd, rows + C + hd + H, ld, conv_k, S_k, y_k, T);
    if (rc != 1) {
        CHECK(rc == 0, "gdp: kernel failed");
        const double ey = rel(y_k, y, (size_t) hd * T), es = rel(S_k, S, ns), ec = rel(conv_k, conv, nc);
        printf("  gdp %s, %d tokens: y %.1e, state %.1e, conv %.1e\n", tiny ? "tiny" : "real", T, ey, es, ec);
        CHECK(ey < 1e-4 && es < 1e-4 && ec == 0, "gdp %s, %d tokens: outputs differ", tiny ? "tiny" : "real", T);
    } else printf("  gdp: not on %s\n", kt_name());
    free(cw); free(al); free(dt); free(nw); free(rows); free(conv); free(S); free(y); free(y_k); free(conv_k); free(S_k);
}

static void wide_case(int tiny, int T, int write, int two) {
    const Ml5Cfg c = cfg(tiny);
    const size_t SD = (size_t) c.streams * c.d;
    float *S = rnd(SD * T, -3, 3), *u = rnd((size_t) c.d * T, -2, 2), *wl = rnd(3, -2, 2), *tl = rnd(3, -3, 3);
    float *r0 = rnd(3, -3, 3), *r1 = rnd(3, -3, 3), *w0 = rnd((size_t) c.d, 0.5f, 1.5f), *w1 = rnd((size_t) c.d, 0.5f, 1.5f);
    float *x0 = rnd((size_t) c.d * T, 0, 0), *x1 = rnd((size_t) c.d * T, 0, 0), *tmp = rnd((size_t) c.d, 0, 0);
    float *S_k = fdup(S, SD * T), *x0_k = rnd((size_t) c.d * T, 0, 0), *x1_k = rnd((size_t) c.d * T, 0, 0);
    for (int t = 0; t < T; ++t) {
        float* St = S + SD * t;
        if (write) ml5_write(&c, St, u + (size_t) c.d * t, wl, tl);
        ml5_read(&c, St, r0, tmp);
        ml5_rmsnorm(tmp, c.d, w0, c.eps, x0 + (size_t) c.d * t);
        if (two) { ml5_read(&c, St, r1, tmp); ml5_rmsnorm(tmp, c.d, w1, c.eps, x1 + (size_t) c.d * t); }
    }
    const int rc = kt_ml5_wide(&c, S_k, write ? u : NULL, wl, tl, r0, w0, x0_k, two ? r1 : NULL, w1, x1_k, T);
    if (rc != 1) {
        CHECK(rc == 0, "wide: kernel failed");
        const double es = rel(S_k, S, SD * T), e0 = rel(x0_k, x0, (size_t) c.d * T), e1 = two ? rel(x1_k, x1, (size_t) c.d * T) : 0;
        printf("  wide %s, %d tokens, write %d, reads %d: streams %.1e, x0 %.1e, x1 %.1e\n", tiny ? "tiny" : "real", T, write, 1 + two, es, e0, e1);
        CHECK(es < 1e-6 && e0 < 1e-5 && e1 < 1e-5, "wide: outputs differ");
    } else printf("  wide: not on %s\n", kt_name());
    free(S); free(u); free(wl); free(tl); free(r0); free(r1); free(w0); free(w1); free(x0); free(x1); free(tmp); free(S_k); free(x0_k); free(x1_k);
}

static void route_case(int tiny, int T) {   // with ties: a few experts share the best logit and bias
    const Ml5Cfg c = cfg(tiny);
    float *lg = rnd((size_t) c.n_exp * T, -4, 4), *bias = rnd((size_t) c.n_exp, -0.1f, 0.1f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < 4; ++j) lg[(size_t) t * c.n_exp + (j * 3 + t) % c.n_exp] = 9.0f;
    for (int j = 0; j < 12 && j < c.n_exp; ++j) bias[j] = 0.05f;
    int32_t *ids = (int32_t*) malloc(sizeof(int32_t) * (size_t) c.top_k * T), *ids_k = (int32_t*) malloc(sizeof(int32_t) * (size_t) c.top_k * T);
    float *wt = rnd((size_t) c.top_k * T, 0, 0), *wt_k = rnd((size_t) c.top_k * T, 0, 0);
    for (int t = 0; t < T; ++t) ml5_route(&c, lg + (size_t) t * c.n_exp, bias, ids + (size_t) t * c.top_k, wt + (size_t) t * c.top_k);
    const int rc = kt_ml5_route(&c, lg, bias, ids_k, wt_k, T);
    if (rc != 1) {
        CHECK(rc == 0, "route: kernel failed");
        const int same = !memcmp(ids, ids_k, sizeof(int32_t) * (size_t) c.top_k * T);
        printf("  route %s, %d tokens: ids %s, weights %.1e\n", tiny ? "tiny" : "real", T, same ? "equal" : "DIFFER", rel(wt_k, wt, (size_t) c.top_k * T));
        CHECK(same && rel(wt_k, wt, (size_t) c.top_k * T) < 1e-6, "route: outputs differ");
    } else printf("  route: not on %s\n", kt_name());
    free(lg); free(bias); free(ids); free(ids_k); free(wt); free(wt_k);
}

static void resnorm_case(void) {
    enum { N = 68, T = 3 };
    float x[N*T], ref[N*T], add[N*T], w[N], want[N*T], got[N*T];
    for (int i = 0; i < N*T; ++i) { ref[i] = x[i] = (i % 13) - 6; add[i] = i * .25f; w[i%N] = (i%N)*.02f; }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) for (int i = 0; i < N*T; ++i) ref[i] += add[i];
        for (int i = 0; i < T; ++i) ml5_rmsnorm(ref+i*N, N, w, 1e-5f, want+i*N);
        int rc = kt_ml5_resnorm(x, pass ? add : NULL, N, w, 1e-5f, got, T);
        CHECK(!rc && !memcmp(x, ref, sizeof x) && rel(got, want, N*T) < 1e-5, "residual norm pass %d", pass);
    }
}

static void crelu2_ln_case(void) {
    const int n = 3 * 4096;
    float *x = rnd((size_t) n, -40, 40), *x_k = fdup(x, (size_t) n);
    ml5_crelu2(x, n, 16.0f);
    int rc = kt_ml5_crelu2(x_k, n, 16.0f);
    if (rc != 1) {
        printf("  crelu2: %.1e\n", rel(x_k, x, (size_t) n));
        CHECK(rc == 0 && rel(x_k, x, (size_t) n) < 1e-6, "crelu2 differs");
    } else printf("  crelu2: not on %s\n", kt_name());
    free(x); free(x_k);
    const int T = 5, ns[2] = {3072, 128};
    for (int i = 0; i < 2; ++i) {
        float *v = rnd((size_t) ns[i] * T, -3, 5), *w = rnd((size_t) ns[i], 0.5f, 1.5f), *b = rnd((size_t) ns[i], -0.5f, 0.5f);
        float *y = rnd((size_t) ns[i] * T, 0, 0), *y_k = rnd((size_t) ns[i] * T, 0, 0);
        for (int t = 0; t < T; ++t) ml5_layernorm(v + (size_t) ns[i] * t, ns[i], w, b, 1e-6f, y + (size_t) ns[i] * t);
        rc = kt_ml5_layernorm(v, ns[i], w, b, 1e-6f, y_k, T);
        if (rc != 1) {
            printf("  layernorm %d: %.1e\n", ns[i], rel(y_k, y, (size_t) ns[i] * T));
            CHECK(rc == 0 && rel(y_k, y, (size_t) ns[i] * T) < 1e-5, "layernorm %d differs", ns[i]);
        } else printf("  layernorm: not on %s\n", kt_name());
        free(v); free(w); free(b); free(y); free(y_k);
    }
}

// The indexer's score of key j for row t, as ml5_ix_select sums it
static double ix_score(const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int j) {
    double tot = 0;
    for (int h = 0; h < c->ix_heads; ++h) {
        double dot = 0;
        for (int d = 0; d < c->ix_dim; ++d) dot += (double) iq[h * c->ix_dim + d] * IK[(size_t) j * c->ix_dim + d];
        if (dot > 0) tot += (double) w[h] * dot;
    }
    return tot;
}

// Indexer rows at positions pos0 .. pos0 + T - 1 over npos keys. Half the keys point away from every query, so their
// score is exactly 0: the top k has ties at 0, which go to the lower key. Then MQA over BF16 caches with that selection
// (and over every key when the row sees at most ix_topk keys).
static void ix_attend_case(int tiny, int npos, int pos0, int T) {
    const Ml5Cfg c = cfg(tiny);
    const int Hh = c.ix_heads, D = c.ix_dim, k = c.ix_topk, nq = c.n_head * c.head_dim, kvw = c.n_kv * c.head_dim;
    float *iq = rnd((size_t) T * Hh * D, -1, 1), *w = rnd((size_t) T * Hh, 0.1f, 1), *IK = rnd((size_t) npos * D, -1, 1);
    for (int t = 0; t < T; ++t)   // all queries positive in dimension 0 and near 0 elsewhere for half the keys' support
        for (int h = 0; h < Hh; ++h) iq[((size_t) t * Hh + h) * D] = 4.0f;
    for (int j = 0; j < npos; j += 2) {   // these keys: strongly negative in dimension 0, so every dot is below 0
        IK[(size_t) j * D] = -64.0f;
    }
    int32_t *sel = (int32_t*) calloc((size_t) T * k, sizeof(int32_t)), *sel_k = (int32_t*) calloc((size_t) T * k, sizeof(int32_t));
    int32_t *nsel = (int32_t*) calloc((size_t) T, sizeof(int32_t)), *nsel_k = (int32_t*) calloc((size_t) T, sizeof(int32_t));
    for (int t = 0; t < T; ++t) nsel[t] = ml5_ix_select(&c, iq + (size_t) t * Hh * D, w + (size_t) t * Hh, IK, pos0 + t + 1, sel + (size_t) t * k);
    int rc = kt_ml5_ix(&c, iq, w, IK, npos, pos0, sel_k, nsel_k, T);
    if (rc != 1) {
        CHECK(rc == 0, "ix: kernel failed");
        int bad = 0, near = 0;
        for (int t = 0; t < T; ++t) {
            if (nsel_k[t] != nsel[t]) { ++bad; continue; }
            if (!nsel[t]) continue;
            double kth = INFINITY;   // the C selection's lowest score
            for (int i = 0; i < k; ++i) kth = fmin(kth, ix_score(&c, iq + (size_t) t * Hh * D, w + (size_t) t * Hh, IK, sel[(size_t) t * k + i]));
            for (int i = 0; i < k; ++i) {
                const int32_t j = sel_k[(size_t) t * k + i];
                if (j == sel[(size_t) t * k + i]) continue;
                const double s = ix_score(&c, iq + (size_t) t * Hh * D, w + (size_t) t * Hh, IK, j);
                if (kth != 0 && fabs(s - kth) <= 1e-5 * fabs(kth)) ++near;   // a near tie above 0: float and double may order it
                else ++bad;
            }
        }
        printf("  ix %s, keys %d, rows from %d, %d rows: %d differ, %d near ties\n", tiny ? "tiny" : "real", npos, pos0, T, bad, near);
        CHECK(!bad, "ix: selections differ");
    } else printf("  ix: not on %s\n", kt_name());

    float* q = rnd((size_t) T * nq, -1, 1);
    uint16_t *Kc = (uint16_t*) malloc(2 * (size_t) npos * kvw), *Vc = (uint16_t*) malloc(2 * (size_t) npos * kvw);
    float *Kf = rnd((size_t) npos * kvw, -1, 1), *Vf = rnd((size_t) npos * kvw, -1, 1);
    for (size_t i = 0; i < (size_t) npos * kvw; ++i) { Kc[i] = f2bf(Kf[i] * 3); Kf[i] = bf2f(Kc[i]); Vc[i] = f2bf(Vf[i]); Vf[i] = bf2f(Vc[i]); }
    float *o = rnd((size_t) T * nq, 0, 0), *o_k = rnd((size_t) T * nq, 0, 0);
    for (int t = 0; t < T; ++t) ml5_attend(&c, q + (size_t) t * nq, Kf, Vf, pos0 + t + 1, sel + (size_t) t * k, nsel[t], o + (size_t) t * nq);
    rc = kt_ml5_attend(&c, q, Kc, Vc, npos, pos0, sel, nsel, o_k, T);
    if (rc != 1) {
        CHECK(rc == 0, "attend: kernel failed");
        printf("  attend %s, keys %d, rows from %d, %d rows: %.1e\n", tiny ? "tiny" : "real", npos, pos0, T, rel(o_k, o, (size_t) T * nq));
        CHECK(rel(o_k, o, (size_t) T * nq) < 1e-4, "attend differs");
    } else printf("  attend: not on %s\n", kt_name());
    free(iq); free(w); free(IK); free(sel); free(sel_k); free(nsel); free(nsel_k); free(q); free(Kc); free(Vc); free(Kf); free(Vf); free(o); free(o_k);
}

int main(void) {
    char err[256];
    if (kt_open(err, sizeof err)) { printf("SKIP: %s\n", err); return 77; }
    printf("test_ml5_kernels on %s\n", kt_name());
    gdp_case(1, 9);
    gdp_case(0, 1);
    gdp_case(0, 6);
    gdp_case(0, 40);
    wide_case(1, 5, 1, 1);
    wide_case(0, 3, 1, 1);
    wide_case(0, 4, 0, 0);
    wide_case(0, 7, 1, 0);
    route_case(1, 4);
    route_case(0, 6);
    crelu2_ln_case();
    resnorm_case();
    ix_attend_case(1, 24, 0, 24);      // the tiny prompt: rows past the top 6 select
    ix_attend_case(0, 300, 0, 300);    // a prompt below the top 2048: every key
    ix_attend_case(0, 2600, 2590, 10);   // decode-sized rows past the top 2048
    ix_attend_case(0, 5000, 4000, 1);
    kt_close();
    printf("test_ml5_kernels: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
