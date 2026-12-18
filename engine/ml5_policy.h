// Per-sequence ML5 draft depth. A cycle emits one target token plus the matched prefix.
// Longer chains also tell us how often a shorter chain would have matched.
#pragma once

typedef struct {
    double cost[4], hits[4], tries[4];
    int samples[4], current, cycles;
} M5Policy;

static inline void m5_observe(M5Policy* s, int depth, int accepted, double seconds) {
    // Ignore initial cache faults. Smooth cycle costs over 16 samples at each depth.
    if (++s->cycles <= 2) return;
    int n = ++s->samples[depth];
    s->cost[depth] += (seconds - s->cost[depth]) / (n < 16 ? n : 16);
    for (int i = 1; i <= 3; ++i) {
        s->hits[i] *= 0.97;
        s->tries[i] *= 0.97;
        if (depth >= i && accepted >= i-1) {
            ++s->tries[i];
            if (accepted >= i) ++s->hits[i];
        }
    }
}

static inline int m5_depth(M5Policy* s) {
    if (s->cycles < 2) return 0;
    if (s->cycles < 26) return (s->cycles - 2) % 4;   // measure each depth six times
    double time[4] = {s->cost[0]}, tokens = 1, p = 1;
    int best = 0;
    for (int i = 1; i <= 3; ++i) {
        // A successful probe must outweigh the prior, even for a rarely used third draft.
        p *= (s->hits[i] + 0.5) / (s->tries[i] + 0.75);
        tokens += p;
        time[i] = s->cost[i] / tokens;
        if (time[i] < time[best]) best = i;
    }
    if (time[best] < time[s->current] * 0.98) s->current = best;
    // Probe other depths periodically so a change in the workload can restart drafting.
    return s->cycles % 16 == 0 ? (s->cycles / 16) % 4 : s->current;
}
