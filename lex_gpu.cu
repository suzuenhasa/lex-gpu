// lex_gpu.cu — CUDA Historical Linguistics Engine:
//   Mode 1 ("ldnd"): All-vs-All ASJP LDND (Levenshtein Distance Normalized Divided) across thousands of world languages
//   Mode 2 ("lexstat"): Exhaustive IPA Needleman-Wunsch + Permutation Sound-Law Discovery (inspired by LingPy/LexStat, List 2012)
//                       across all pairs of languages, outputting:
//                         (a) Semantic-matched vs random-permutation Z-score (blind cognate & ancient loanword detection!)
//                         (b) Top regular sound-correspondence matrices LOD(sound_a <-> sound_b) (e.g. Grimm's Law!)
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra lex_gpu.cu -o lex_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int MAX_WLEN = 24;   // Max phonetic segments per word
static constexpr int N_CLASSES = 32;  // 28 Dolgopolsky/SCA phonetic sound classes + padding

// Compute normalized Needleman-Wunsch similarity in [0, 1] between two sound-class strings
// using a 32x32 symmetric articulatory substitution score matrix (stored in constant memory).
__constant__ float c_sub[N_CLASSES * N_CLASSES];

__device__ __forceinline__ float nw_similarity(
    const uint8_t* a, int la,
    const uint8_t* b, int lb,
    float gap_pen)
{
    if (la == 0 || lb == 0) return 0.0f;
    if (la > MAX_WLEN) la = MAX_WLEN;
    if (lb > MAX_WLEN) lb = MAX_WLEN;

    float prev[MAX_WLEN + 1];
    float curr[MAX_WLEN + 1];

    for (int j = 0; j <= lb; ++j) prev[j] = -gap_pen * (float)j;

    for (int i = 1; i <= la; ++i) {
        uint8_t ca = a[i - 1];
        curr[0] = -gap_pen * (float)i;
        for (int j = 1; j <= lb; ++j) {
            uint8_t cb = b[j - 1];
            float s_diag = prev[j - 1] + c_sub[(int)ca * N_CLASSES + (int)cb];
            float s_up   = prev[j]     - gap_pen;
            float s_left = curr[j - 1] - gap_pen;
            float best = s_diag;
            if (s_up > best) best = s_up;
            if (s_left > best) best = s_left;
            curr[j] = best;
        }
        for (int j = 0; j <= lb; ++j) prev[j] = curr[j];
    }
    float score = prev[lb];
    // Normalize by max possible self-score of the longer word (exact match = 1.0)
    float max_len = (float)(la > lb ? la : lb);
    return score / max_len;
}

// Compute exact Levenshtein Normalized Distance (LDN in [0, 1]) for ASJP world language tree
__device__ __forceinline__ float ldn_dist(
    const uint8_t* a, int la,
    const uint8_t* b, int lb)
{
    if (la == 0 || lb == 0) return 1.0f;
    if (la > MAX_WLEN) la = MAX_WLEN;
    if (lb > MAX_WLEN) lb = MAX_WLEN;

    uint8_t prev[MAX_WLEN + 1];
    uint8_t curr[MAX_WLEN + 1];
    for (int j = 0; j <= lb; ++j) prev[j] = (uint8_t)j;
    for (int i = 1; i <= la; ++i) {
        uint8_t ca = a[i - 1];
        curr[0] = (uint8_t)i;
        for (int j = 1; j <= lb; ++j) {
            uint8_t cost = (ca == b[j - 1]) ? 0 : 1;
            uint8_t d1 = prev[j - 1] + cost;
            uint8_t d2 = prev[j] + 1;
            uint8_t d3 = curr[j - 1] + 1;
            uint8_t m = d1 < d2 ? d1 : d2;
            if (d3 < m) m = d3;
            curr[j] = m;
        }
        for (int j = 0; j <= lb; ++j) prev[j] = curr[j];
    }
    int maxl = la > lb ? la : lb;
    return (float)prev[lb] / (float)maxl;
}

// Kernel 1: All-vs-All Language Pair Similarity + Permutation Z-score!
// Words packed as:
//   word_chars[L, C, MAX_WLEN]  (uint8 sound class IDs)
//   word_lens [L, C]            (uint8 length; 0 = missing concept)
// Each thread handles 1 language pair (l1, l2) with l1 < l2 (or 1 block per pair for huge C=1016!)
// Using 1 block (128 threads) per language pair (l1, l2) gives massive coalesced parallelism for C=1016!
__global__ void lang_pair_lexstat_kernel(
    const uint8_t* __restrict__ word_chars,
    const uint8_t* __restrict__ word_lens,
    const int32_t* __restrict__ pair_l1,
    const int32_t* __restrict__ pair_l2,
    float*         __restrict__ out_matched_mean,
    float*         __restrict__ out_null_mean,
    float*         __restrict__ out_zscore,
    float*         __restrict__ out_cognate_frac,
    int32_t*       __restrict__ out_n_shared,
    int n_pairs, int C, int use_ldnd, int n_null_shifts, float gap_pen)
{
    int pid = blockIdx.x;
    if (pid >= n_pairs) return;
    int l1 = pair_l1[pid];
    int l2 = pair_l2[pid];

    const uint8_t* len1 = word_lens + (size_t)l1 * C;
    const uint8_t* len2 = word_lens + (size_t)l2 * C;
    const uint8_t* ch1  = word_chars + (size_t)l1 * C * MAX_WLEN;
    const uint8_t* ch2  = word_chars + (size_t)l2 * C * MAX_WLEN;

    float loc_sum_m = 0.0f;
    float loc_cog   = 0.0f;
    int   loc_cnt_m = 0;
    float loc_sum_n = 0.0f;
    float loc_ssq_n = 0.0f;
    int   loc_cnt_n = 0;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        int la = (int)len1[c];
        int lb = (int)len2[c];
        if (la > 0 && lb > 0) {
            const uint8_t* wa = ch1 + (size_t)c * MAX_WLEN;
            const uint8_t* wb = ch2 + (size_t)c * MAX_WLEN;
            float s = use_ldnd ? (1.0f - ldn_dist(wa, la, wb, lb))
                               : nw_similarity(wa, la, wb, lb, gap_pen);
            loc_sum_m += s;
            if (s >= 0.45f) loc_cog += 1.0f;
            loc_cnt_m++;

            // Semantic-shuffled null: compare concept c in l1 with (c + shift*prime) % C in l2!
            for (int sh = 1; sh <= n_null_shifts; ++sh) {
                int c2 = (c + sh * 37) % C;
                if (c2 == c) c2 = (c2 + 1) % C;
                int lb2 = (int)len2[c2];
                if (lb2 > 0) {
                    const uint8_t* wb2 = ch2 + (size_t)c2 * MAX_WLEN;
                    float sn = use_ldnd ? (1.0f - ldn_dist(wa, la, wb2, lb2))
                                        : nw_similarity(wa, la, wb2, lb2, gap_pen);
                    loc_sum_n += sn;
                    loc_ssq_n += sn * sn;
                    loc_cnt_n++;
                }
            }
        }
    }

    __shared__ float s_m[128], s_cog[128], s_n[128], s_n2[128];
    __shared__ int   s_cm[128], s_cn[128];
    int tid = threadIdx.x;
    s_m[tid] = loc_sum_m; s_cog[tid] = loc_cog; s_cm[tid] = loc_cnt_m;
    s_n[tid] = loc_sum_n; s_n2[tid] = loc_ssq_n; s_cn[tid] = loc_cnt_n;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_m[tid]   += s_m[tid + s];
            s_cog[tid] += s_cog[tid + s];
            s_cm[tid]  += s_cm[tid + s];
            s_n[tid]   += s_n[tid + s];
            s_n2[tid]  += s_n2[tid + s];
            s_cn[tid]  += s_cn[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int cm = s_cm[0];
        int cn = s_cn[0];
        out_n_shared[pid] = cm;
        if (cm > 0 && cn > 1) {
            float mm = s_m[0] / (float)cm;
            float mn = s_n[0] / (float)cn;
            float vn = (s_n2[0] / (float)cn) - mn * mn;
            if (vn < 1e-6f) vn = 1e-6f;
            float se = sqrtf(vn / (float)cm);
            out_matched_mean[pid] = mm;
            out_null_mean[pid]    = mn;
            out_zscore[pid]       = (mm - mn) / se;
            out_cognate_frac[pid] = s_cog[0] / (float)cm;
        } else {
            out_matched_mean[pid] = 0.0f;
            out_null_mean[pid]    = 0.0f;
            out_zscore[pid]       = 0.0f;
            out_cognate_frac[pid] = 0.0f;
        }
    }
}

// Kernel 2: Exact Needleman-Wunsch Traceback Sound-Law Matrix (32x32 attested vs null counts!)
// For a requested list of language pairs (e.g. English-German for Grimm's Law, Finnish-Hungarian,
// Finnish-Proto/Germanic/Russian loanwords), aligns all matched concepts vs null and accumulates
// exact sound-class alignment counts C_obs[p, a, b] and C_null[p, a, b]!
__global__ void sound_law_matrix_kernel(
    const uint8_t* __restrict__ word_chars,
    const uint8_t* __restrict__ word_lens,
    const int32_t* __restrict__ pair_l1,
    const int32_t* __restrict__ pair_l2,
    uint32_t*      __restrict__ obs_counts,   // [n_pairs, N_CLASSES * N_CLASSES]
    uint32_t*      __restrict__ null_counts,  // [n_pairs, N_CLASSES * N_CLASSES]
    int n_pairs, int C, float gap_pen)
{
    int pid = blockIdx.x;
    if (pid >= n_pairs) return;
    int l1 = pair_l1[pid];
    int l2 = pair_l2[pid];

    const uint8_t* len1 = word_lens + (size_t)l1 * C;
    const uint8_t* len2 = word_lens + (size_t)l2 * C;
    const uint8_t* ch1  = word_chars + (size_t)l1 * C * MAX_WLEN;
    const uint8_t* ch2  = word_chars + (size_t)l2 * C * MAX_WLEN;

    __shared__ uint32_t sm_obs[N_CLASSES * N_CLASSES];
    __shared__ uint32_t sm_nul[N_CLASSES * N_CLASSES];
    for (int i = threadIdx.x; i < N_CLASSES * N_CLASSES; i += blockDim.x) {
        sm_obs[i] = 0;
        sm_nul[i] = 0;
    }
    __syncthreads();

    auto trace_align = [&](const uint8_t* a, int la, const uint8_t* b, int lb, uint32_t* mat, float min_sim) {
        if (la <= 0 || lb <= 0) return;
        if (la > MAX_WLEN) la = MAX_WLEN;
        if (lb > MAX_WLEN) lb = MAX_WLEN;
        float dp[(MAX_WLEN + 1) * (MAX_WLEN + 1)];
        uint8_t bt[(MAX_WLEN + 1) * (MAX_WLEN + 1)];
        int W = lb + 1;
        for (int j = 0; j <= lb; ++j) { dp[j] = -gap_pen * j; bt[j] = 2; }
        for (int i = 1; i <= la; ++i) {
            dp[i * W] = -gap_pen * i; bt[i * W] = 1;
            uint8_t ca = a[i - 1];
            for (int j = 1; j <= lb; ++j) {
                uint8_t cb = b[j - 1];
                float sd = dp[(i - 1) * W + (j - 1)] + c_sub[(int)ca * N_CLASSES + (int)cb];
                float su = dp[(i - 1) * W + j] - gap_pen;
                float sl = dp[i * W + (j - 1)] - gap_pen;
                float best = sd; uint8_t dir = 0;
                if (su > best) { best = su; dir = 1; }
                if (sl > best) { best = sl; dir = 2; }
                dp[i * W + j] = best;
                bt[i * W + j] = dir;
            }
        }
        float sim = dp[la * W + lb] / (float)(la > lb ? la : lb);
        if (sim < min_sim) return;
        int i = la, j = lb;
        while (i > 0 && j > 0) {
            uint8_t d = bt[i * W + j];
            if (d == 0) {
                atomicAdd(&mat[(int)a[i - 1] * N_CLASSES + (int)b[j - 1]], 1u);
                i--; j--;
            } else if (d == 1) { i--; }
            else { j--; }
        }
    };

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        int la = (int)len1[c];
        int lb = (int)len2[c];
        if (la > 0 && lb > 0) {
            const uint8_t* wa = ch1 + (size_t)c * MAX_WLEN;
            const uint8_t* wb = ch2 + (size_t)c * MAX_WLEN;
            trace_align(wa, la, wb, lb, sm_obs, 0.25f);
            // 4 null semantic shifts
            for (int sh = 1; sh <= 4; ++sh) {
                int c2 = (c + sh * 41) % C;
                if (c2 == c) c2 = (c2 + 1) % C;
                int lb2 = (int)len2[c2];
                if (lb2 > 0) {
                    trace_align(wa, la, ch2 + (size_t)c2 * MAX_WLEN, lb2, sm_nul, -10.0f);
                }
            }
        }
    }
    __syncthreads();

    uint32_t* dst_o = obs_counts  + (size_t)pid * N_CLASSES * N_CLASSES;
    uint32_t* dst_n = null_counts + (size_t)pid * N_CLASSES * N_CLASSES;
    for (int i = threadIdx.x; i < N_CLASSES * N_CLASSES; i += blockDim.x) {
        dst_o[i] = sm_obs[i];
        dst_n[i] = sm_nul[i];
    }
}

// Binary input:
//   int32 mode (0 = all-vs-all lexstat/ldnd, 1 = sound_law_matrix)
//   int32 L, C, n_pairs, use_ldnd, n_null_shifts; float32 gap_pen;
//   float32 sub_mat[32*32];
//   uint8 word_lens[L*C];
//   uint8 word_chars[L*C*24];
//   int32 pair_l1[n_pairs];
//   int32 pair_l2[n_pairs];
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    FILE* fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen"); return 1; }
    int32_t mode, L, C, n_pairs, use_ldnd, n_null_shifts;
    float gap_pen;
    if (fread(&mode, 4, 1, fin) != 1 || fread(&L, 4, 1, fin) != 1 ||
        fread(&C, 4, 1, fin) != 1 || fread(&n_pairs, 4, 1, fin) != 1 ||
        fread(&use_ldnd, 4, 1, fin) != 1 || fread(&n_null_shifts, 4, 1, fin) != 1 ||
        fread(&gap_pen, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad header\n"); return 1;
    }
    float h_sub[N_CLASSES * N_CLASSES];
    if (fread(h_sub, 4, N_CLASSES * N_CLASSES, fin) != N_CLASSES * N_CLASSES) return 1;
    std::vector<uint8_t> h_lens((size_t)L * C);
    std::vector<uint8_t> h_chars((size_t)L * C * MAX_WLEN);
    std::vector<int32_t> h_l1(n_pairs), h_l2(n_pairs);
    if (fread(h_lens.data(), 1, h_lens.size(), fin) != h_lens.size() ||
        fread(h_chars.data(), 1, h_chars.size(), fin) != h_chars.size() ||
        fread(h_l1.data(), 4, n_pairs, fin) != (size_t)n_pairs ||
        fread(h_l2.data(), 4, n_pairs, fin) != (size_t)n_pairs) {
        fprintf(stderr, "Truncated input\n"); return 1;
    }
    fclose(fin);

    CHECK_CUDA(cudaMemcpyToSymbol(c_sub, h_sub, sizeof(h_sub)));
    uint8_t *d_lens = nullptr, *d_chars = nullptr;
    int32_t *d_l1 = nullptr, *d_l2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lens, h_lens.size()));
    CHECK_CUDA(cudaMalloc(&d_chars, h_chars.size()));
    CHECK_CUDA(cudaMalloc(&d_l1, (size_t)n_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_l2, (size_t)n_pairs * 4));
    CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), h_lens.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_chars, h_chars.data(), h_chars.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_l1, h_l1.data(), (size_t)n_pairs * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_l2, h_l2.data(), (size_t)n_pairs * 4, cudaMemcpyHostToDevice));

    if (mode == 0) {
        float *d_mm = nullptr, *d_mn = nullptr, *d_z = nullptr, *d_cog = nullptr;
        int32_t *d_nsh = nullptr;
        CHECK_CUDA(cudaMalloc(&d_mm,  (size_t)n_pairs * 4));
        CHECK_CUDA(cudaMalloc(&d_mn,  (size_t)n_pairs * 4));
        CHECK_CUDA(cudaMalloc(&d_z,   (size_t)n_pairs * 4));
        CHECK_CUDA(cudaMalloc(&d_cog, (size_t)n_pairs * 4));
        CHECK_CUDA(cudaMalloc(&d_nsh, (size_t)n_pairs * 4));

        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        // Batch in chunks of 65535 blocks
        int bsz = 65535;
        for (int off = 0; off < n_pairs; off += bsz) {
            int cur = (off + bsz <= n_pairs) ? bsz : (n_pairs - off);
            lang_pair_lexstat_kernel<<<cur, 128>>>(
                d_chars, d_lens, d_l1 + off, d_l2 + off,
                d_mm + off, d_mn + off, d_z + off, d_cog + off, d_nsh + off,
                cur, C, use_ldnd, n_null_shifts, gap_pen
            );
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double aligns = (double)n_pairs * C * (1 + n_null_shifts);
        printf("lex-gpu [mode=0]: L=%d langs, C=%d concepts, %d pairs | %.4f s | %.2fM alignments/s (%.2fM total)\n",
               L, C, n_pairs, sec, aligns / sec / 1e6, aligns / 1e6);

        std::vector<float> h_mm(n_pairs), h_mn(n_pairs), h_z(n_pairs), h_cog(n_pairs);
        std::vector<int32_t> h_nsh(n_pairs);
        CHECK_CUDA(cudaMemcpy(h_mm.data(), d_mm, (size_t)n_pairs * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_mn.data(), d_mn, (size_t)n_pairs * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_z.data(),  d_z,  (size_t)n_pairs * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_cog.data(),d_cog,(size_t)n_pairs * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_nsh.data(),d_nsh,(size_t)n_pairs * 4, cudaMemcpyDeviceToHost));

        FILE* fout = fopen(argv[2], "wb");
        fwrite(h_mm.data(), 4, n_pairs, fout);
        fwrite(h_mn.data(), 4, n_pairs, fout);
        fwrite(h_z.data(),  4, n_pairs, fout);
        fwrite(h_cog.data(),4, n_pairs, fout);
        fwrite(h_nsh.data(),4, n_pairs, fout);
        fclose(fout);
        cudaFree(d_mm); cudaFree(d_mn); cudaFree(d_z); cudaFree(d_cog); cudaFree(d_nsh);
    } else {
        size_t msz = (size_t)n_pairs * N_CLASSES * N_CLASSES * 4;
        uint32_t *d_obs = nullptr, *d_nul = nullptr;
        CHECK_CUDA(cudaMalloc(&d_obs, msz));
        CHECK_CUDA(cudaMalloc(&d_nul, msz));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        sound_law_matrix_kernel<<<n_pairs, 128>>>(
            d_chars, d_lens, d_l1, d_l2, d_obs, d_nul, n_pairs, C, gap_pen
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("lex-gpu [mode=1 sound-laws]: %d language pairs x %d concepts | %.4f s\n", n_pairs, C, sec);

        std::vector<uint32_t> h_obs((size_t)n_pairs * N_CLASSES * N_CLASSES);
        std::vector<uint32_t> h_nul((size_t)n_pairs * N_CLASSES * N_CLASSES);
        CHECK_CUDA(cudaMemcpy(h_obs.data(), d_obs, msz, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_nul.data(), d_nul, msz, cudaMemcpyDeviceToHost));
        FILE* fout = fopen(argv[2], "wb");
        fwrite(h_obs.data(), 4, h_obs.size(), fout);
        fwrite(h_nul.data(), 4, h_nul.size(), fout);
        fclose(fout);
        cudaFree(d_obs); cudaFree(d_nul);
    }

    cudaFree(d_lens); cudaFree(d_chars); cudaFree(d_l1); cudaFree(d_l2);
    return 0;
}
