#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LENGTH_E0 80
#define LENGTH_E1 160
#define DIST_E0 11
#define DIST_E1 31

static inline int length_bin(int n) { return (n >= LENGTH_E0) + (n >= LENGTH_E1); }
static inline int distance_bin(int d) { return (d >= DIST_E0) + (d >= DIST_E1); }

void decision_matrix_c(const float *raw, const float *bonus, int n,
                       const int8_t *pool_mask,
                       float temperature,
                       const float *length_thresholds,
                       const float *distance_offsets,
                       float *out) {
    for (int i = 0; i < n * n; ++i) out[i] = -1e9f;
    int lb = length_bin(n);
    float lthr = length_thresholds[lb];
    for (int i = 0; i < n; ++i) {
        for (int j = i + 4; j < n; ++j) {
            if (pool_mask != NULL && !pool_mask[i * n + j]) continue;
            int db = distance_bin(j - i);
            float v = raw[i * n + j] / temperature;
            v = v + bonus[i * n + j];
            v = v - lthr;
            v = v - distance_offsets[db];
            out[i * n + j] = v;
        }
    }
}

/* Returns number of pairs written into pi/pj (capacity 2*n). */
int nussinov_c(const float *scores, int n, int min_loop, int *pi, int *pj) {
    float *dp = (float *)calloc((size_t)n * (size_t)n, sizeof(float));
    int32_t *trace = (int32_t *)calloc((size_t)n * (size_t)n, sizeof(int32_t));
    if (!dp || !trace) { free(dp); free(trace); return -1; }
    for (int length = min_loop + 2; length <= n; ++length) {
        for (int i = 0; i + length - 1 < n; ++i) {
            int j = i + length - 1;
            float best = dp[i * n + (j - 1)];
            int choice = 0;
            float value = dp[(i + 1) * n + j];
            if (value > best) { best = value; choice = 1; }
            value = dp[(i + 1) * n + (j - 1)] + scores[i * n + j];
            if (value > best) { best = value; choice = 2; }
            if (j - i >= 2) {
                int split = 0;
                int k = i + 1;
                float split_best = dp[i * n + k] + dp[(k + 1) * n + j];
                for (++k; k < j; ++k) {
                    float sv = dp[i * n + k] + dp[(k + 1) * n + j];
                    if (sv > split_best) { split_best = sv; split = k - (i + 1); }
                }
                if (split_best > best) { best = split_best; choice = 3 + i + 1 + split; }
            }
            dp[i * n + j] = best;
            trace[i * n + j] = choice;
        }
    }
    int count = 0;
    int *si = (int *)malloc(sizeof(int) * 2 * n + 16);
    int *sj = (int *)malloc(sizeof(int) * 2 * n + 16);
    int cap = 2 * n + 8;
    int top = 0;
    si[top] = 0; sj[top] = n - 1; top++;
    while (top > 0) {
        top--;
        int i = si[top], j = sj[top];
        if (i >= j) continue;
        int choice = trace[i * n + j];
        if (top + 2 >= cap) {
            cap *= 2;
            si = (int *)realloc(si, sizeof(int) * cap);
            sj = (int *)realloc(sj, sizeof(int) * cap);
        }
        if (choice == 0) {
            si[top] = i; sj[top] = j - 1; top++;
        } else if (choice == 1) {
            si[top] = i + 1; sj[top] = j; top++;
        } else if (choice == 2) {
            if (count < 2 * n) { pi[count] = i; pj[count] = j; count++; }
            si[top] = i + 1; sj[top] = j - 1; top++;
        } else {
            int split = choice - 3;
            si[top] = i; sj[top] = split; top++;
            si[top] = split + 1; sj[top] = j; top++;
        }
    }
    free(si); free(sj); free(dp); free(trace);
    return count;
}
