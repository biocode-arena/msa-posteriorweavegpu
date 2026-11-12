// Shared host/device dynamic-programming cell functions for the pairwise
// posterior computation (log-space forward/backward of a 3- or 5-state pair
// automaton, evaluated in anti-diagonal order).  The same code is compiled
// by nvcc for the CUDA kernel and by g++ for the CPU path.
#pragma once
#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

#define NSTATE 5          // M, X1, Y1, X2, Y2
#define NEGV (-1.0e30f)   // log(0)
#define NALPHA 24

struct Trans {
  float initM, initI[2];      // start -> state
  float tMM, tMI[2], tII[2], tIM[2];
  float tMIe[2], tIIe[2];     // terminal (end-gap) variants of open / extend
  int nI;                     // number of insert state pairs (1 or 2)
  int adapt;                  // 0: fixed; 1: long-gap extension adapts to the pair's length
                              // difference (normalised close); 2: same, close weight unchanged
  float pscale;               // profile mode: multiplier of the profile-profile score
  int pmode;                  // profile mode: 0 log-average odds, 1 average log-odds
  float mixw;                 // weight of this model in the ensemble (weights sum to 1)
  int pad1;
};

struct Model {
  float sub[NALPHA][NALPHA];  // match emission log-odds
  Trans t;
};

struct PairJob {
  int xoff, yoff, n, m;  // offsets into the concatenated residue codes; lengths
  long long moff;        // offset (floats) of the matrix buffers
  long long roff;        // offset (floats) of the rolling buffers
  long long ooff;        // offset (entries) of the sparse output
  int ocap;              // capacity of the sparse output
  float lgE;             // log of the pair-specific long-gap extension probability
};

#define NPROF 20
// match emission source: plain residue pair lookup, or (profile mode) the log
// of the average odds between two per-residue amino-acid profiles
struct Emit {
  const float (*sub)[NALPHA];
  const uint8_t* x;
  const uint8_t* y;
  const float* fx;  // profile rows of x (fx[i*NPROF + a]); nullptr = plain mode
  const float* gy;  // odds-transformed profile rows of y
  float pscale;
  int pmode;
};

struct Entry {
  int i, j;  // 1-based residue indices
  float v;
};

#ifdef __CUDACC__
// device: exact log-sum-exp
HD float lse2(float a, float b) {
  float mx = a > b ? a : b;
  float d = (a > b ? b : a) - mx;
  return d < -17.0f ? mx : mx + log1pf(expf(d));
}
HD float lse3(float a0, float a1, float a2) {
  float mx = a0 > a1 ? a0 : a1;
  mx = mx > a2 ? mx : a2;
  return mx + logf(expf(a0 - mx) + expf(a1 - mx) + expf(a2 - mx));
}
HD float lse5(float a0, float a1, float a2, float a3, float a4) {
  float mx = a0 > a1 ? a0 : a1;
  mx = mx > a2 ? mx : a2;
  mx = mx > a3 ? mx : a3;
  mx = mx > a4 ? mx : a4;
  return mx + logf(expf(a0 - mx) + expf(a1 - mx) + expf(a2 - mx) + expf(a3 - mx) + expf(a4 - mx));
}
#else
// host: log(1 + exp(-d)) from a linearly interpolated table (|error| < 2e-5)
#define LSE_TAB_RES 64
#define LSE_TAB_MAX 17
struct LseTable {
  float t[LSE_TAB_MAX * LSE_TAB_RES + 2];
  LseTable() {
    for (int i = 0; i < LSE_TAB_MAX * LSE_TAB_RES + 2; i++) t[i] = (float)log1p(exp(-(double)i / LSE_TAB_RES));
  }
};
inline const float* lse_table() {
  static const LseTable T;
  return T.t;
}
static const float* const g_lse_tab = lse_table();
inline float lse2(float a, float b) {
  float mx = a > b ? a : b;
  float d = mx - (a > b ? b : a);
  if (!(d < (float)LSE_TAB_MAX)) return mx;
  float f = d * LSE_TAB_RES;
  int k = (int)f;
  f -= (float)k;
  const float* t = g_lse_tab;
  return mx + t[k] + f * (t[k + 1] - t[k]);
}
inline float lse3(float a0, float a1, float a2) { return lse2(lse2(a0, a1), a2); }
inline float lse5(float a0, float a1, float a2, float a3, float a4) {
  return lse2(lse2(lse2(a0, a1), lse2(a2, a3)), a4);
}
#endif

// pair-specific transition weights
HD Trans eff_trans(const Trans& T0, float lgE) {
  Trans T = T0;
  if (T.adapt && T.nI > 1 && lgE > T.tII[1]) {
    T.tII[1] = lgE;
    if (lgE > T.tIIe[1]) T.tIIe[1] = lgE;
    if (T.adapt == 1) T.tIM[1] = logf(1.0f - expf(lgE));
  }
  return T;
}

HD float emit(const Emit& E, int i, int j) {  // 0-based residue indices
  if (E.fx) {
    const float* a = E.fx + (long long)i * NPROF;
    const float* b = E.gy + (long long)j * NPROF;
    float s = 0.0f;
    for (int q = 0; q < NPROF; q++) s += a[q] * b[q];
    return E.pscale * (E.pmode ? s : logf(s));
  }
  return E.sub[E.x[i]][E.y[j]];
}

// rolling buffer layout: buf[s * st + i], s = state, i = row index (0..n)

// forward cell (i,j); p1 = diagonal d-1, p2 = diagonal d-2, cur = diagonal d
HD void fwd_cell(const Emit& E, const Trans& M, int n, int m, int i, int j,
                 const float* p1, const float* p2, float* cur, int st) {
  const int nI = M.nI;
  float fM = NEGV, fX0 = NEGV, fY0 = NEGV, fX1 = NEGV, fY1 = NEGV;
  if (i == 0 && j == 0) {
    fM = 0.0f;
  } else {
    if (i >= 1 && j >= 1) {
      float e = emit(E, i - 1, j - 1);
      if (i == 1 && j == 1) {
        fM = M.initM + e;
      } else {
        int k = i - 1;
        float a0 = p2[k] + M.tMM;
        float a1 = p2[st + k] + M.tIM[0];
        float a2 = p2[2 * st + k] + M.tIM[0];
        if (nI > 1) {
          float a3 = p2[3 * st + k] + M.tIM[1];
          float a4 = p2[4 * st + k] + M.tIM[1];
          fM = e + lse5(a0, a1, a2, a3, a4);
        } else {
          fM = e + lse3(a0, a1, a2);
        }
      }
    }
    if (i >= 1) {  // X states: predecessor (i-1, j) on diagonal d-1, index i-1
      bool term = (j == 0 || j == m);
      if (i == 1 && j == 0) {
        fX0 = M.initI[0];
        if (nI > 1) fX1 = M.initI[1];
      } else {
        float pm = p1[i - 1];
        fX0 = lse2(pm + (term ? M.tMIe[0] : M.tMI[0]), p1[st + i - 1] + (term ? M.tIIe[0] : M.tII[0]));
        if (nI > 1)
          fX1 = lse2(pm + (term ? M.tMIe[1] : M.tMI[1]), p1[3 * st + i - 1] + (term ? M.tIIe[1] : M.tII[1]));
      }
    }
    if (j >= 1) {  // Y states: predecessor (i, j-1) on diagonal d-1, index i
      bool term = (i == 0 || i == n);
      if (i == 0 && j == 1) {
        fY0 = M.initI[0];
        if (nI > 1) fY1 = M.initI[1];
      } else {
        float pm = p1[i];
        fY0 = lse2(pm + (term ? M.tMIe[0] : M.tMI[0]), p1[2 * st + i] + (term ? M.tIIe[0] : M.tII[0]));
        if (nI > 1)
          fY1 = lse2(pm + (term ? M.tMIe[1] : M.tMI[1]), p1[4 * st + i] + (term ? M.tIIe[1] : M.tII[1]));
      }
    }
  }
  cur[i] = fM;
  cur[st + i] = fX0;
  cur[2 * st + i] = fY0;
  if (nI > 1) {
    cur[3 * st + i] = fX1;
    cur[4 * st + i] = fY1;
  }
}

// log partition function from the last forward diagonal (cell (n,m))
HD float final_Z(const Trans& M, const float* cur, int st, int n) {
  float z = lse2(cur[n], lse2(cur[st + n], cur[2 * st + n]));
  if (M.nI > 1) z = lse2(z, lse2(cur[3 * st + n], cur[4 * st + n]));
  return z;
}

// backward cell (i,j); n1 = diagonal d+1, n2 = diagonal d+2, cur = diagonal d
HD void bwd_cell(const Emit& E, const Trans& M, int n, int m, int i, int j,
                 const float* n1, const float* n2, float* cur, int st) {
  const int nI = M.nI;
  float bM = 0.0f, bX0 = 0.0f, bY0 = 0.0f, bX1 = 0.0f, bY1 = 0.0f;
  if (!(i == n && j == m)) {
    float mm = NEGV;
    if (i < n && j < m) mm = emit(E, i, j) + n2[i + 1];
    bool termX = (j == 0 || j == m), termY = (i == 0 || i == n);
    float x0 = NEGV, y0 = NEGV, x1 = NEGV, y1 = NEGV;
    if (i < n) {
      x0 = n1[st + i + 1];
      if (nI > 1) x1 = n1[3 * st + i + 1];
    }
    if (j < m) {
      y0 = n1[2 * st + i];
      if (nI > 1) y1 = n1[4 * st + i];
    }
    bool origin = (i == 0 && j == 0);
    {
      float a0 = mm + (origin ? M.initM : M.tMM);
      float a1 = x0 + (origin ? M.initI[0] : (termX ? M.tMIe[0] : M.tMI[0]));
      float a2 = y0 + (origin ? M.initI[0] : (termY ? M.tMIe[0] : M.tMI[0]));
      if (nI > 1) {
        float a3 = x1 + (origin ? M.initI[1] : (termX ? M.tMIe[1] : M.tMI[1]));
        float a4 = y1 + (origin ? M.initI[1] : (termY ? M.tMIe[1] : M.tMI[1]));
        bM = lse5(a0, a1, a2, a3, a4);
      } else {
        bM = lse3(a0, a1, a2);
      }
    }
    float c0 = mm + M.tIM[0];
    bX0 = lse2(c0, x0 + (termX ? M.tIIe[0] : M.tII[0]));
    bY0 = lse2(c0, y0 + (termY ? M.tIIe[0] : M.tII[0]));
    if (nI > 1) {
      float c1 = mm + M.tIM[1];
      bX1 = lse2(c1, x1 + (termX ? M.tIIe[1] : M.tII[1]));
      bY1 = lse2(c1, y1 + (termY ? M.tIIe[1] : M.tII[1]));
    }
  }
  cur[i] = bM;
  cur[st + i] = bX0;
  cur[2 * st + i] = bY0;
  if (nI > 1) {
    cur[3 * st + i] = bX1;
    cur[4 * st + i] = bY1;
  }
}

// maximum-expected-accuracy cell: best sum of match posteriors up to (i,j)
HD float mea_cell(int i, int j, const float* p1, const float* p2, float post) {
  float v = 0.0f;
  if (i >= 1 && j >= 1) v = p2[i - 1] + post;
  if (i >= 1) {
    float a = p1[i - 1];
    v = v > a ? v : a;
  }
  if (j >= 1) {
    float a = p1[i];
    v = v > a ? v : a;
  }
  return v;
}

// GPU entry points (gpu.cu); with -DNO_CUDA they are stubs in main.cpp
#ifdef __cplusplus
#include <vector>
bool gpu_init();
void gpu_set_threads(int t);  // host threads used for unpacking results
// Runs all jobs on CUDA device 0.  out[p] receives the unsorted sparse
// posterior entries of job p, status[p] = 1 on success, 0 if the job must be
// redone on the CPU.  Returns false if CUDA failed altogether.
// F / G: optional per-residue profiles (seqbytes x NPROF) and their K odds transforms
// (K x seqbytes x NPROF); nullptr selects plain residue scoring.
bool gpu_run(const Model* models, int K, int combine, const uint8_t* seqs, size_t seqbytes, const float* F,
             const float* G, std::vector<PairJob>& jobs, float cutoff, std::vector<std::vector<Entry>>& out,
             std::vector<float>& mea, std::vector<char>& status, int maxBlock, int ocapPerRes, int verbose);
// One consistency pass on the GPU.  The target pool (suffix T) holds the
// matrices of the pairs x<y whose values are transformed; the factor pool
// holds the matrices of all ordered pairs used as P_xz / P_zy factors (it may
// be thresholded more strictly).  nval receives the new values of the target
// entries.  mass / Mres (optional): per-row posterior mass of every ordered pair
// (indexed like rp) and its weighted sum per residue, for the evidence-weighted
// normalisation.  Returns false on failure (caller falls back to the CPU).
bool gpu_consistency(int N, const int* len, const int* rpOffT, const int* rpT, size_t nrpT, const int* colT,
                     const float* valT, size_t nnzUpper, const int* rpOff, const int* rp, size_t nrp, const int* col,
                     const float* val, size_t nnzTotal, const float* w, float inv, float* nval, const float* mass,
                     const float* Mres, const int* soff, size_t nRes, int cnorm, int verbose);
#endif
