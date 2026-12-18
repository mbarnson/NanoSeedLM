// nslm/lib_ml5_ops.c - the Mistral Large 5 operations of one token (nslm/ml5_ops.h).
#include "ml5_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double sigm(double x) { return 1.0 / (1.0 + exp(-x)); }
static double softplus(double x) { return x > 20 ? x : log1p(exp(x)); }   // torch's threshold

void ml5_read(const Ml5Cfg* c, const float* S, const float* read_logit, float* x) {
    double f[8];
    for (int i = 0; i < c->streams; ++i) f[i] = sigm(read_logit[i]);
    for (int j = 0; j < c->d; ++j) {
        double acc = 0;
        for (int i = 0; i < c->streams; ++i) acc += f[i] * S[(size_t) i * c->d + j];
        x[j] = (float) acc;
    }
}

void ml5_write(const Ml5Cfg* c, float* S, const float* u, const float* write_logit, const float* retention_logit) {
    for (int i = 0; i < c->streams; ++i) {
        const double keep = 1.0 - c->max_forget * sigm(-(double) retention_logit[i]), wr = 2.0 * sigm(write_logit[i]);
        float* s = S + (size_t) i * c->d;
        for (int j = 0; j < c->d; ++j) s[j] = (float) (s[j] * keep + wr * u[j]);
    }
}

void ml5_rmsnorm(const float* x, int n, const float* w, float eps, float* y) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const double r = 1.0 / sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = (float) (x[i] * r * w[i]);
}

void ml5_layernorm(const float* x, int n, const float* w, const float* b, float eps, float* y) {
    double m = 0, v = 0;
    for (int i = 0; i < n; ++i) m += x[i];
    m /= n;
    for (int i = 0; i < n; ++i) v += (x[i] - m) * (x[i] - m);
    const double r = 1.0 / sqrt(v / n + eps);
    for (int i = 0; i < n; ++i) y[i] = (float) ((x[i] - m) * r * w[i] + b[i]);
}

void ml5_crelu2(float* x, int n, float clamp) {
    for (int i = 0; i < n; ++i) {
        const double t = clamp * tanh((double) x[i] / clamp);
        x[i] = t > 0 ? (float) (t * t) : 0.0f;
    }
}

size_t ml5_gdp_conv_len(const Ml5Cfg* c) { return (size_t) (c->g_conv - 1) * (size_t) ml5_cfg_gdp_conv(c); }
size_t ml5_gdp_state_len(const Ml5Cfg* c) { return (size_t) c->g_heads * (size_t) c->g_dk * (size_t) c->g_dv; }

static void l2norm(float* v, int n, double scale) {
    double ss = 0;
    for (int j = 0; j < n; ++j) ss += (double) v[j] * v[j];
    const double s = scale / sqrt(ss + 1e-6);
    for (int j = 0; j < n; ++j) v[j] = (float) (v[j] * s);
}

void ml5_gdp_token(const Ml5Cfg* c, const Ml5GdpW* w, const float* raw, const float* z, const float* a, const float* b,
                   float* conv, float* S, float* y) {
    const int H = c->g_heads, dk = c->g_dk, dv = c->g_dv, hh = c->g_hh, K = c->g_conv, C = ml5_cfg_gdp_conv(c);
    float* cv = (float*) malloc(sizeof(float) * (size_t) C);
    for (int ch = 0; ch < C; ++ch) {   // causal_conv1d: out = sum_j w[j] in[t - (K - 1) + j], then silu
        double acc = (double) w->conv_w[(size_t) ch * K + K - 1] * raw[ch];
        for (int j = 0; j < K - 1; ++j) acc += (double) w->conv_w[(size_t) ch * K + j] * conv[(size_t) j * C + ch];
        cv[ch] = (float) (acc * sigm(acc));
    }
    if (K > 1) {
        memmove(conv, conv + C, sizeof(float) * (size_t) (K - 2) * C);
        memcpy(conv + (size_t) (K - 2) * C, raw, sizeof(float) * (size_t) C);
    }
    float *q = cv, *k = cv + (size_t) H * dk, *v = k + (size_t) H * hh * dk;   // q [H][dk], k [H][hh][dk], v [H][hh][dv]
    for (int h = 0; h < H; ++h) l2norm(q + (size_t) h * dk, dk, 1.0 / sqrt((double) dk));
    for (int i = 0; i < H * hh; ++i) l2norm(k + (size_t) i * dk, dk, 1.0);
    double* kv = (double*) malloc(sizeof(double) * (size_t) dv);
    for (int h = 0; h < H; ++h) {
        float* St = S + (size_t) h * dk * dv;   // [dk][dv]
        const double g = exp(-exp((double) w->A_log[h]) * softplus((double) a[h] + w->dt_bias[h]));
        for (size_t e = 0; e < (size_t) dk * dv; ++e) St[e] = (float) (St[e] * g);
        for (int s = 0; s < hh; ++s) {
            const float* ks = k + ((size_t) h * hh + s) * dk;
            const float* vs = v + ((size_t) h * hh + s) * dv;
            const double beta = sigm(b[h * hh + s]);
            for (int i = 0; i < dv; ++i) kv[i] = 0;
            for (int j = 0; j < dk; ++j)
                for (int i = 0; i < dv; ++i) kv[i] += (double) St[(size_t) j * dv + i] * ks[j];
            for (int i = 0; i < dv; ++i) kv[i] = beta * (vs[i] - kv[i]);
            for (int j = 0; j < dk; ++j)
                for (int i = 0; i < dv; ++i) St[(size_t) j * dv + i] = (float) (St[(size_t) j * dv + i] + ks[j] * kv[i]);
        }
        const float* qh = q + (size_t) h * dk;
        float* yo = y + (size_t) h * dv;
        double ss = 0;
        for (int i = 0; i < dv; ++i) {   // o = S^T q, gated by silu(z) before the norm (norm_before_gate=False)
            double o = 0;
            for (int j = 0; j < dk; ++j) o += (double) St[(size_t) j * dv + i] * qh[j];
            const double zz = z[(size_t) h * dv + i];
            o *= zz * sigm(zz);
            yo[i] = (float) o;
            ss += o * o;
        }
        const double r = 1.0 / sqrt(ss / dv + c->eps);
        for (int i = 0; i < dv; ++i) yo[i] = (float) (yo[i] * r * w->norm_w[(size_t) h * dv + i]);
    }
    free(kv);
    free(cv);
}

void ml5_route(const Ml5Cfg* c, const float* logits, const float* bias, int32_t* ids, float* wt) {
    const int E = c->n_exp, k = c->top_k;
    double* s = (double*) malloc(sizeof(double) * (size_t) E);
    double* key = (double*) malloc(sizeof(double) * (size_t) E);
    for (int e = 0; e < E; ++e) { s[e] = sigm(logits[e]); key[e] = s[e] + bias[e]; }
    double sum = 0;
    for (int j = 0; j < k; ++j) {   // selection by key, ties to the lower expert
        int best = -1;
        for (int e = 0; e < E; ++e) {
            int used = 0;
            for (int i = 0; i < j && !used; ++i) used = ids[i] == e;
            if (!used && (best < 0 || key[e] > key[best])) best = e;
        }
        ids[j] = best;
        sum += s[best];
    }
    for (int j = 0; j < k; ++j) wt[j] = (float) (s[ids[j]] / sum * c->routed_scale);
    free(key);
    free(s);
}

typedef struct { double v; int32_t j; } Scored;
static int by_score(const void* a, const void* b) {   // higher score first, then the lower key
    const Scored *x = (const Scored*) a, *y = (const Scored*) b;
    return x->v > y->v ? -1 : x->v < y->v ? 1 : (x->j > y->j) - (x->j < y->j);
}
static int ascending(const void* a, const void* b) { return (*(const int32_t*) a > *(const int32_t*) b) - (*(const int32_t*) a < *(const int32_t*) b); }

int ml5_ix_select(const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int n, int32_t* sel) {
    if (n <= c->ix_topk) return 0;
    const int Hh = c->ix_heads, D = c->ix_dim;
    Scored* sc = (Scored*) malloc(sizeof(Scored) * (size_t) n);
    for (int j = 0; j < n; ++j) {
        double tot = 0;
        for (int h = 0; h < Hh; ++h) {
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += (double) iq[(size_t) h * D + d] * IK[(size_t) j * D + d];
            if (dot > 0) tot += (double) w[h] * dot;
        }
        sc[j] = (Scored) {tot, j};
    }
    qsort(sc, (size_t) n, sizeof(Scored), by_score);
    for (int i = 0; i < c->ix_topk; ++i) sel[i] = sc[i].j;
    qsort(sel, (size_t) c->ix_topk, sizeof(int32_t), ascending);
    free(sc);
    return c->ix_topk;
}

void ml5_attend(const Ml5Cfg* c, const float* q, const float* K, const float* V, int n, const int32_t* sel, int nsel, float* o) {
    const int hd = c->head_dim, rep = c->n_head / c->n_kv, m = nsel ? nsel : n;
    double* p = (double*) malloc(sizeof(double) * (size_t) m);
    const double scale = 1.0 / sqrt((double) hd);
    for (int h = 0; h < c->n_head; ++h) {
        const float* qh = q + (size_t) h * hd;
        const int kvh = h / rep;
        double mx = -INFINITY, sum = 0;
        for (int i = 0; i < m; ++i) {
            const float* kj = K + ((size_t) (nsel ? sel[i] : i) * c->n_kv + kvh) * hd;
            double dot = 0;
            for (int d = 0; d < hd; ++d) dot += (double) qh[d] * kj[d];
            p[i] = dot * scale;
            if (p[i] > mx) mx = p[i];
        }
        for (int i = 0; i < m; ++i) { p[i] = exp(p[i] - mx); sum += p[i]; }
        for (int d = 0; d < hd; ++d) {
            double acc = 0;
            for (int i = 0; i < m; ++i) acc += p[i] * V[((size_t) (nsel ? sel[i] : i) * c->n_kv + kvh) * hd + d];
            o[(size_t) h * hd + d] = (float) (acc / sum);
        }
    }
    free(p);
}
