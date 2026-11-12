// PosteriorWeaveGPU - consistency-based protein multiple sequence aligner.
// See NOTES.md for the algorithm description.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "dp.h"
#include "matrices.h"

#ifdef NO_CUDA
bool gpu_init() { return false; }
void gpu_set_threads(int) {}
bool gpu_run(const Model*, int, int, const uint8_t*, size_t, const float*, const float*, std::vector<PairJob>&, float,
             std::vector<std::vector<Entry>>&, std::vector<float>&, std::vector<char>&, int, int, int) {
  return false;
}
bool gpu_consistency(int, const int*, const int*, const int*, size_t, const int*, const float*, size_t, const int*,
                     const int*, size_t, const int*, const float*, size_t, const float*, float, float*, const float*,
                     const float*, const int*, size_t, int, int) {
  return false;
}
#endif

// ---------------------------------------------------------------- utilities
static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int g_threads = 1;

template <class F>
static void parallel_for(size_t n, F fn) {
  int nt = g_threads;
  if ((size_t)nt > n) nt = (int)n;
  if (nt <= 1) {
    for (size_t i = 0; i < n; i++) fn(i, 0);
    return;
  }
  std::atomic<size_t> next(0);
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t]() {
      for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= n) break;
        fn(i, t);
      }
    });
  for (auto& t : th) t.join();
}

static std::map<std::string, double> g_opt = {
    {"K", 2},          // number of ensemble models (1 = HMM only, 2 = HMM + PF)
    {"combine", 1},    // 1 = root mean square of the model posteriors, 0 = mean
    {"mixw0", -1},     // ensemble weight of the pair HMM (-1: equal weights)
    {"cutoff", 0.01},  // sparse posterior cutoff
    {"reps", 2},       // consistency transformation passes
    {"cscale", 1},     // 1: consistency cutoffs follow the global posterior shrinkage (0: absolute)
    {"cnorm", 0},      // consistency normalisation: 0 total weight; evidence-weighted: 1 geometric, 2 max, 3 mean
    {"ctau", 0.03},    // minimum posterior of the P_xz / P_zy factors used by the consistency sums
    {"reps1", -1},     // consistency passes before the profile pass (-1: same as reps)
    {"refine", 0},     // random bipartition refinement iterations (off: no gain measured)
    {"treeref", 0},    // tree-edge refinement rounds (off: no gain measured)
    {"weighted", 1},   // sequence weighting in consistency / profile scores
    {"gpumin", 4.0e7}, // minimum DP work (cells x models x passes) to use the GPU
    {"gpu", -1},       // 1 force GPU, 0 force CPU, -1 auto
    {"profpass", 1},   // profile re-scoring passes
    {"prof_comb", 2},   // 0 replace the first-pass posteriors, 1 mean, 2 root mean square
    {"prof_w", 0.5},    // weight of the profile-pass posteriors in the combination
    {"prof_beta", 1.2}, // multiplier of the profile-profile score
    {"prof_mode", 1},   // 0 log-average odds, 1 average log-odds
    {"prof_self", 3.0}, // weight of the residue itself in its profile
    {"prof_mix", 1.0},  // weight multiplier of the aligned residues
    {"wpow", 1.0},     // exponent applied to the tree-derived sequence weights
    {"wprof", 1},      // use the weights in the profile-profile scores (0: only in consistency)
    {"gpucons", 1},    // run the consistency transformation on the GPU when the GPU is in use
    {"maxblock", 0},
    {"ocap", 0},       // sparse output capacity per residue on the GPU (0: built-in default)
    {"verbose", 0},
    // model 0: pair HMM with two insert state pairs (short / long gaps)
    {"h_beta", 1.0},
    {"h_d1", 0.0119511066},
    {"h_d2", 0.008008334786},
    {"h_e1", 0.3965826333},
    {"h_e2", 0.8988758326},
    {"h_pm", 0.6814756989},
    {"h_p1", 8.615339902e-05},
    {"h_p2", 0.1591759622},
    {"h_eterm", 0.97}, // terminal extension probability of the long-gap state (-1: same as internal)
    {"h_mat", 0},      // 0 BLOSUM62, 1 BLOSUM45, 2 BLOSUM80, 3 GONNET250, 4 PAM250
    // model 1: partition function of affine-gap global alignment
    {"p_beta", 0.87},  // multiplies the natural-log-odds matrix
    {"p_go", 4.4},     // gap open cost (nats, already scaled)
    {"p_ge", 0.2},     // gap extension cost (nats)
    {"p_geterm", 0.05}, // terminal gap extension cost (-1: same as internal)
    {"p_goterm", -1},
    {"p_mat", 3},
    {"p_go2", -1},     // PF long-gap state: open cost (nats); -1 disables the state
    {"p_ge2", 0.105},
    {"p_go2term", -1}, {"p_ge2term", -1}, {"q_ge2term", -1}, {"r_ge2term", -1},
    {"q_beta", 1.0}, {"q_go", 5.0}, {"q_ge", 0.4}, {"q_geterm", -1}, {"q_goterm", -1}, {"q_mat", 1},
    {"q_go2", -1}, {"q_ge2", 0.105}, {"q_go2term", -1},
    {"r_beta", 1.0}, {"r_go", 5.0}, {"r_ge", 0.4}, {"r_geterm", -1}, {"r_goterm", -1}, {"r_mat", 2},
    {"r_go2", -1}, {"r_ge2", 0.105}, {"r_go2term", -1},
    {"h_oterm", -1},   // terminal open probability of the long-gap state (-1: same as internal)
    {"adapt", 0},      // c > 0: long-gap extension = max(e2, D/(D+c)), D = length difference
    {"seed", 1},
};
static double P(const char* k) { return g_opt.at(k); }

// ---------------------------------------------------------------- sequences
static const char* ALPHA = "ARNDCQEGHILKMFPSTWYVBZX*";
static uint8_t res_code(char c) {
  c = (char)toupper((unsigned char)c);
  if (c == 'U') c = 'C';
  if (c == 'O') c = 'K';
  if (c == 'J') c = 'L';
  const char* p = strchr(ALPHA, c);
  if (!p || c == '*' || c == 0) return 22;
  return (uint8_t)(p - ALPHA);
}

struct Seq {
  std::string header, res;
};

static bool read_fasta(const char* fn, std::vector<Seq>& seqs) {
  std::ifstream in(fn);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '>') {
      seqs.push_back(Seq());
      seqs.back().header = line.substr(1);
    } else if (!seqs.empty()) {
      for (char c : line) {
        if (isspace((unsigned char)c)) continue;
        if (c == '-' || c == '.' || c == '~' || c == '+' || c == '#') continue;  // strip gap symbols
        seqs.back().res.push_back(c);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------- models
static const float (*mat_by_id(int id))[24] {
  switch (id) {
    case 1: return MAT_BLOSUM45;
    case 2: return MAT_BLOSUM80;
    case 3: return MAT_GONNET250;
    case 4: return MAT_PAM250;
    default: return MAT_BLOSUM62;
  }
}

static void build_models(std::vector<Model>& models) {
  int K = (int)P("K");
  models.clear();
  {
    Model Mo;
    memset(&Mo, 0, sizeof(Mo));
    Trans& M = Mo.t;
    const float (*mat)[24] = mat_by_id((int)P("h_mat"));
    float beta = (float)P("h_beta");
    for (int a = 0; a < 24; a++)
      for (int b = 0; b < 24; b++) Mo.sub[a][b] = beta * mat[a][b];
    double d1 = P("h_d1"), d2 = P("h_d2"), e1 = P("h_e1"), e2 = P("h_e2");
    M.nI = 2;
    M.adapt = P("adapt") > 0 ? 1 : 0;
    M.initM = (float)log(P("h_pm"));
    M.initI[0] = (float)log(P("h_p1"));
    M.initI[1] = (float)log(P("h_p2"));
    M.tMM = (float)log(1 - 2 * d1 - 2 * d2);
    M.tMI[0] = (float)log(d1);
    M.tMI[1] = (float)log(d2);
    M.tII[0] = (float)log(e1);
    M.tII[1] = (float)log(e2);
    M.tIM[0] = (float)log(1 - e1);
    M.tIM[1] = (float)log(1 - e2);
    double et = P("h_eterm");
    for (int k = 0; k < 2; k++) {
      M.tMIe[k] = M.tMI[k];
      M.tIIe[k] = M.tII[k];
    }
    if (et > 0) M.tIIe[1] = (float)log(std::max(et, e2));
    if (P("h_oterm") > 0) M.tMIe[1] = (float)log(P("h_oterm"));
    models.push_back(Mo);
  }
  for (int mi = 1; mi < K; mi++) {
    const std::string pre = mi == 1 ? "p_" : (mi == 2 ? "q_" : "r_");
    auto PP = [&](const char* k) { return g_opt.at(pre + k); };
    Model Mo;
    memset(&Mo, 0, sizeof(Mo));
    Trans& M = Mo.t;
    const float (*mat)[24] = mat_by_id((int)PP("mat"));
    float beta = (float)PP("beta");
    for (int a = 0; a < 24; a++)
      for (int b = 0; b < 24; b++) Mo.sub[a][b] = beta * mat[a][b];
    bool lng = PP("go2") > 0;
    M.nI = lng ? 2 : 1;
    M.adapt = (lng && P("adapt") > 0) ? 2 : 0;
    M.initM = 0;
    M.tMM = 0;
    M.tMI[0] = -(float)PP("go");
    M.tII[0] = -(float)PP("ge");
    M.tIM[0] = 0;
    M.tMIe[0] = PP("goterm") >= 0 ? -(float)PP("goterm") : M.tMI[0];
    M.tIIe[0] = PP("geterm") >= 0 ? -(float)PP("geterm") : M.tII[0];
    M.initI[0] = M.tMIe[0];
    if (lng) {
      M.tMI[1] = -(float)PP("go2");
      M.tII[1] = -(float)PP("ge2");
      M.tIM[1] = 0;
      M.tMIe[1] = PP("go2term") >= 0 ? -(float)PP("go2term") : M.tMI[1];
      M.tIIe[1] = PP("ge2term") >= 0 ? -(float)PP("ge2term") : M.tII[1];
      M.initI[1] = M.tMIe[1];
    } else {
      M.tMI[1] = M.tII[1] = M.tIM[1] = M.tMIe[1] = M.tIIe[1] = M.initI[1] = NEGV;
    }
    models.push_back(Mo);
  }
}

// ensemble weights: model 0 gets mixw0 (default 1/K), the others share the rest
static void set_mix_weights(std::vector<Model>& models) {
  const int K = (int)models.size();
  double w0 = P("mixw0");
  if (!(w0 > 0 && w0 < 1) || K < 2) w0 = 1.0 / K;
  for (int k = 0; k < K; k++) models[k].t.mixw = (float)(k == 0 ? w0 : (1.0 - w0) / (K - 1));
  if (K == 1) models[0].t.mixw = 1.0f;
}

// ---------------------------------------------------------------- CPU pair DP
struct Work {
  std::vector<float> R, FM, PO;
};

static void cpu_pair(const Model* models, int K, int combine, const uint8_t* x, int n, const uint8_t* y,
                     int m, const float* fx, const float* gy, size_t gstride, float lgE, float cutoff, std::vector<Entry>& out, float& mea, Work& w) {
  const int st = n + 1;
  const long long rst = (long long)NSTATE * st;
  const size_t cells = (size_t)(n + 1) * (m + 1);
  if (w.R.size() < (size_t)(3 * rst)) w.R.resize(3 * rst);
  if (w.FM.size() < cells) w.FM.resize(cells);
  if (w.PO.size() < cells) w.PO.resize(cells);
  float* R = w.R.data();
  float* FM = w.FM.data();
  float* PO = w.PO.data();
  out.clear();
  for (int k = 0; k < K; k++) {
    Emit E;
    E.sub = models[k].sub;
    E.x = x;
    E.y = y;
    E.fx = fx;
    E.gy = fx ? gy + (size_t)k * gstride : nullptr;
    E.pscale = models[k].t.pscale;
    E.pmode = models[k].t.pmode;
    const Trans M = eff_trans(models[k].t, lgE);
    const float mixw = M.mixw;
    long long off = 0;
    for (int d = 0; d <= n + m; d++) {
      const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
      float* cur = R + (d % 3) * rst;
      const float* p1 = R + ((d + 2) % 3) * rst;
      const float* p2 = R + ((d + 1) % 3) * rst;
      for (int i = lo; i <= hi; i++) {
        fwd_cell(E, M, n, m, i, d - i, p1, p2, cur, st);
        FM[off + (i - lo)] = cur[i];
      }
      off += hi - lo + 1;
    }
    const float Z = final_Z(M, R + ((n + m) % 3) * rst, st, n);
    for (int d = n + m; d >= 0; d--) {
      const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
      off -= hi - lo + 1;
      float* cur = R + (d % 3) * rst;
      const float* n1 = R + ((d + 1) % 3) * rst;
      const float* n2 = R + ((d + 2) % 3) * rst;
      for (int i = lo; i <= hi; i++) {
        const int j = d - i;
        bwd_cell(E, M, n, m, i, j, n1, n2, cur, st);
        const long long idx = off + (i - lo);
        float pv = 0.0f;
        if (i >= 1 && j >= 1) {
          pv = expf(FM[idx] + cur[i] - Z);
          if (!(pv <= 1.0f)) pv = 1.0f;
        }
        if (combine) pv = pv * pv;
        pv *= mixw;
        float acc = (k == 0) ? pv : PO[idx] + pv;
        if (k == K - 1) {
          if (combine) acc = sqrtf(acc);
          if (acc >= cutoff) out.push_back(Entry{i, j, acc});
        }
        PO[idx] = acc;
      }
    }
  }
  long long off = 0;
  for (int d = 0; d <= n + m; d++) {
    const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
    float* cur = R + (long long)(d % 3) * st;
    const float* p1 = R + (long long)((d + 2) % 3) * st;
    const float* p2 = R + (long long)((d + 1) % 3) * st;
    for (int i = lo; i <= hi; i++) cur[i] = mea_cell(i, d - i, p1, p2, PO[off + (i - lo)]);
    off += hi - lo + 1;
  }
  mea = R[(long long)((n + m) % 3) * st + n];
}

// ---------------------------------------------------------------- sparse matrices
struct SMat {
  int n = 0, m = 0;
  std::vector<int> rp;  // n+1
  std::vector<int> col;
  std::vector<float> val;
};

static void build_smat(SMat& S, int n, int m, const std::vector<Entry>& ents) {
  S.n = n;
  S.m = m;
  S.rp.assign(n + 1, 0);
  for (const Entry& e : ents) S.rp[e.i]++;  // row i-1 counted at rp[i]
  for (int r = 0; r < n; r++) S.rp[r + 1] += S.rp[r];
  S.col.resize(ents.size());
  S.val.resize(ents.size());
  std::vector<int> pos(S.rp.begin(), S.rp.end() - 1);
  std::vector<std::pair<int, float>> tmp(ents.size());
  for (const Entry& e : ents) tmp[pos[e.i - 1]++] = std::make_pair(e.j - 1, e.v);
  for (int r = 0; r < n; r++) std::sort(tmp.begin() + S.rp[r], tmp.begin() + S.rp[r + 1]);
  for (size_t q = 0; q < tmp.size(); q++) {
    S.col[q] = tmp[q].first;
    S.val[q] = tmp[q].second;
  }
}

static void transpose(const SMat& A, SMat& T) {
  T.n = A.m;
  T.m = A.n;
  T.rp.assign(T.n + 1, 0);
  for (int c : A.col) T.rp[c + 1]++;
  for (int r = 0; r < T.n; r++) T.rp[r + 1] += T.rp[r];
  T.col.resize(A.col.size());
  T.val.resize(A.val.size());
  std::vector<int> pos(T.rp.begin(), T.rp.end() - 1);
  for (int r = 0; r < A.n; r++)
    for (int q = A.rp[r]; q < A.rp[r + 1]; q++) {
      int p = pos[A.col[q]]++;
      T.col[p] = r;
      T.val[p] = A.val[q];
    }
}

// element-wise combination of two sparse matrices with the same shape
// mode 1: weighted mean, mode 2: weighted root mean square (wa + wb = 1)
static void combine_smat(const SMat& A, const SMat& B, SMat& O, int mode, float wa, float wb, float cutoff) {
  O.n = A.n;
  O.m = A.m;
  O.rp.assign(A.n + 1, 0);
  O.col.clear();
  O.val.clear();
  for (int i = 0; i < A.n; i++) {
    int p = A.rp[i], pe = A.rp[i + 1], q = B.rp[i], qe = B.rp[i + 1];
    while (p < pe || q < qe) {
      int c;
      float va = 0, vb = 0;
      if (q >= qe || (p < pe && A.col[p] < B.col[q])) {
        c = A.col[p];
        va = A.val[p++];
      } else if (p >= pe || B.col[q] < A.col[p]) {
        c = B.col[q];
        vb = B.val[q++];
      } else {
        c = A.col[p];
        va = A.val[p++];
        vb = B.val[q++];
      }
      float v = mode == 2 ? sqrtf(wa * va * va + wb * vb * vb) : wa * va + wb * vb;
      if (v >= cutoff) {
        O.col.push_back(c);
        O.val.push_back(v);
      }
    }
    O.rp[i + 1] = (int)O.col.size();
  }
}

// ---------------------------------------------------------------- consistency
// Row masses m_xy(i) = min(1, sum_j P_xy(i,j)) for every ordered pair and their weighted sums
// Mres(x,i) = sum_{z != x} w_z m_xz(i); used by the evidence-weighted normalisation.
struct Masses {
  std::vector<std::vector<float>> row;  // [x*N+y][i]
  std::vector<float> Mres;              // [soff[x]+i]
};
static void compute_masses(const std::vector<SMat>& S, int N, const std::vector<int>& soff, size_t R,
                           const std::vector<float>& w, Masses& M) {
  M.row.assign((size_t)N * N, std::vector<float>());
  M.Mres.assign(R + 1, 0.0f);
  parallel_for((size_t)N, [&](size_t xi, int) {
    int x = (int)xi;
    for (int y = 0; y < N; y++) {
      if (y == x) continue;
      const SMat& A = S[(size_t)x * N + y];
      std::vector<float>& r = M.row[(size_t)x * N + y];
      r.assign(A.n + 1, 0.0f);
      for (int i = 0; i < A.n; i++) {
        float t = 0;
        for (int q = A.rp[i]; q < A.rp[i + 1]; q++) t += A.val[q];
        r[i] = t > 1.0f ? 1.0f : t;
        M.Mres[soff[x] + i] += w[y] * r[i];
      }
    }
  });
}

static void consistency(std::vector<SMat>& S, int N, const std::vector<float>& w, float cutoff, float tau,
                        const Masses* MS, const std::vector<int>& soff, int cnorm) {
  std::vector<std::pair<int, int>> pairs;
  for (int x = 0; x < N; x++)
    for (int y = x + 1; y < N; y++) pairs.push_back({x, y});
  double sumw = 0;
  for (int i = 0; i < N; i++) sumw += w[i];
  std::vector<SMat> NSm(pairs.size());
  std::vector<std::vector<float>> Wt(g_threads);
  parallel_for(pairs.size(), [&](size_t pi, int tid) {
    int x = pairs[pi].first, y = pairs[pi].second;
    const SMat& A = S[(size_t)x * N + y];
    const int n = A.n, m = A.m;
    std::vector<float>& W = Wt[tid];
    if (W.size() < (size_t)n * m) W.resize((size_t)n * m);
    for (int i = 0; i < n; i++)
      for (int q = A.rp[i]; q < A.rp[i + 1]; q++) W[(size_t)i * m + A.col[q]] = 0.0f;
    for (int z = 0; z < N; z++) {
      if (z == x || z == y) continue;
      const SMat& XZ = S[(size_t)x * N + z];
      const SMat& ZY = S[(size_t)z * N + y];
      if (XZ.col.empty() || ZY.col.empty()) continue;
      const float wz = w[z];
      for (int i = 0; i < n; i++) {
        float* Wr = &W[(size_t)i * m];
        for (int q = XZ.rp[i]; q < XZ.rp[i + 1]; q++) {
          const int k = XZ.col[q];
          if (XZ.val[q] < tau) continue;
          const float v1 = XZ.val[q] * wz;
          const int b = ZY.rp[k], e = ZY.rp[k + 1];
          const int* zc = ZY.col.data();
          const float* zv = ZY.val.data();
          for (int r = b; r < e; r++)
            if (zv[r] >= tau) Wr[zc[r]] += v1 * zv[r];
        }
      }
    }
    SMat& O = NSm[pi];
    O.n = n;
    O.m = m;
    O.rp.assign(n + 1, 0);
    const float wxy = w[x] + w[y];
    const float inv = (float)(1.0 / sumw);
    for (int i = 0; i < n; i++) {
      for (int q = A.rp[i]; q < A.rp[i + 1]; q++) {
        float v;
        if (MS) {
          const int j = A.col[q];
          const float dx = wxy + MS->Mres[soff[x] + i] - w[y] * MS->row[(size_t)x * N + y][i];
          const float dy = wxy + MS->Mres[soff[y] + j] - w[x] * MS->row[(size_t)y * N + x][j];
          const float den = cnorm == 2 ? std::max(dx, dy) : (cnorm == 3 ? 0.5f * (dx + dy) : sqrtf(dx * dy));
          v = (wxy * A.val[q] + W[(size_t)i * m + j]) / den;
        } else {
          v = (wxy * A.val[q] + W[(size_t)i * m + A.col[q]]) * inv;
        }
        if (v >= cutoff) {
          O.col.push_back(A.col[q]);
          O.val.push_back(v > 1.0f ? 1.0f : v);
        }
      }
      O.rp[i + 1] = (int)O.col.size();
    }
  });
  // the x<y matrices are replaced; pruning and transposition happen in finish_consistency()
  parallel_for(pairs.size(), [&](size_t pi, int) {
    int x = pairs[pi].first, y = pairs[pi].second;
    S[(size_t)x * N + y] = std::move(NSm[pi]);
  });
}

// total posterior mass of the x<y matrices
static double upper_mass(const std::vector<SMat>& S, int N) {
  std::vector<double> part(N, 0.0);
  parallel_for((size_t)N, [&](size_t x, int) {
    double t = 0;
    for (int y = (int)x + 1; y < N; y++)
      for (float v : S[x * N + y].val) t += v;
    part[x] = t;
  });
  double tot = 0;
  for (double t : part) tot += t;
  return tot;
}

// scales the x<y matrices by mul (capped at 1), drops entries below thr and rebuilds the transposes
static void finish_consistency(std::vector<SMat>& S, int N, float thr, float mul) {
  std::vector<std::pair<int, int>> pairs;
  for (int x = 0; x < N; x++)
    for (int y = x + 1; y < N; y++) pairs.push_back({x, y});
  parallel_for(pairs.size(), [&](size_t pi, int) {
    int x = pairs[pi].first, y = pairs[pi].second;
    SMat& A = S[(size_t)x * N + y];
    int k = 0;
    for (int i = 0; i < A.n; i++) {
      const int b = A.rp[i], e = A.rp[i + 1];
      A.rp[i] = k;
      for (int q = b; q < e; q++) {
        float v = A.val[q] * mul;
        if (v >= thr) {
          A.col[k] = A.col[q];
          A.val[k] = v > 1.0f ? 1.0f : v;
          k++;
        }
      }
    }
    A.rp[A.n] = k;
    A.col.resize(k);
    A.val.resize(k);
    transpose(A, S[(size_t)y * N + x]);
  });
}

// uninitialised buffer (std::vector would zero-fill gigabytes on one thread)
template <class T>
struct RawBuf {
  T* p = nullptr;
  explicit RawBuf(size_t n) { p = (T*)malloc((n ? n : 1) * sizeof(T)); }
  ~RawBuf() { free(p); }
  RawBuf(const RawBuf&) = delete;
  RawBuf& operator=(const RawBuf&) = delete;
  T* data() { return p; }
  T& operator[](size_t i) { return p[i]; }
};

// GPU variant of one consistency pass; returns false if the GPU could not be used.
static bool consistency_gpu(std::vector<SMat>& S, int N, const std::vector<int>& len, const std::vector<float>& w,
                            float cutoff, float tau, const Masses* MS, const std::vector<int>& soff, size_t R,
                            int cnorm, int verbose) {
  double sumw = 0;
  const double tPack = now_s();
  for (int i = 0; i < N; i++) sumw += w[i];
  // target pool: x<y matrices (full pattern)
  std::vector<int> up;
  for (int x = 0; x < N; x++)
    for (int y = x + 1; y < N; y++) up.push_back(x * N + y);
  const size_t nUp = up.size();
  std::vector<size_t> nzT(nUp + 1, 0), rpsT(nUp + 1, 0);
  for (size_t o = 0; o < nUp; o++) {
    const SMat& A = S[up[o]];
    nzT[o + 1] = nzT[o] + A.col.size();
    rpsT[o + 1] = rpsT[o] + (size_t)A.n + 1;
  }
  // factor pool: all ordered pairs, entries >= tau
  const size_t nAll = (size_t)N * N;
  std::vector<size_t> nzF(nAll + 1, 0), rpsF(nAll + 1, 0);
  {
    std::vector<size_t> cnt(nAll, 0);
    parallel_for(nAll, [&](size_t o, int) {
      const SMat& A = S[o];
      size_t c = 0;
      for (float v : A.val) c += v >= tau;
      cnt[o] = c;
    });
    for (size_t o = 0; o < nAll; o++) {
      nzF[o + 1] = nzF[o] + cnt[o];
      rpsF[o + 1] = rpsF[o] + (size_t)S[o].n + 1;
    }
  }
  const size_t nnzUpper = nzT.back(), nrpT = rpsT.back(), nnzTotal = nzF.back(), nrp = rpsF.back();
  const size_t lim = ((size_t)1 << 31) - 16;
  if (nnzTotal >= lim || nrp >= lim || nnzUpper >= lim || nrpT >= lim) return false;
  std::vector<int> rpOffT(nAll, 0), rpOff(nAll, 0);
  RawBuf<int> rpT(nrpT + 1), colT(nnzUpper + 1), rp(nrp + 1), col(nnzTotal + 1);
  RawBuf<float> valT(nnzUpper + 1), val(nnzTotal + 1);
  if (!rpT.p || !colT.p || !rp.p || !col.p || !valT.p || !val.p) return false;
  parallel_for(nUp, [&](size_t o, int) {
    const SMat& A = S[up[o]];
    rpOffT[up[o]] = (int)rpsT[o];
    const int base = (int)nzT[o];
    for (int r = 0; r <= A.n; r++) rpT[rpsT[o] + r] = base + A.rp[r];
    std::copy(A.col.begin(), A.col.end(), colT.data() + base);
    std::copy(A.val.begin(), A.val.end(), valT.data() + base);
  });
  parallel_for(nAll, [&](size_t o, int) {
    const SMat& A = S[o];
    rpOff[o] = (int)rpsF[o];
    int pos = (int)nzF[o];
    for (int r = 0; r < A.n; r++) {
      rp[rpsF[o] + r] = pos;
      for (int q = A.rp[r]; q < A.rp[r + 1]; q++)
        if (A.val[q] >= tau) {
          col[pos] = A.col[q];
          val[pos] = A.val[q];
          pos++;
        }
    }
    rp[rpsF[o] + A.n] = pos;
  });
  if (verbose) fprintf(stderr, "[cons] pack %.3f s\n", now_s() - tPack);
  RawBuf<float> nval(nnzUpper + 1);
  if (!nval.p) return false;
  std::vector<float> massPool;
  if (MS) {
    massPool.assign(nrp + 1, 0.0f);
    parallel_for(nAll, [&](size_t o, int) {
      const std::vector<float>& r = MS->row[o];
      std::copy(r.begin(), r.end(), massPool.begin() + rpsF[o]);
    });
  }
  double tA = now_s();
  if (!gpu_consistency(N, len.data(), rpOffT.data(), rpT.data(), nrpT, colT.data(), valT.data(), nnzUpper,
                       rpOff.data(), rp.data(), nrp, col.data(), val.data(), nnzTotal, w.data(), (float)(1.0 / sumw),
                       nval.data(), MS ? massPool.data() : nullptr, MS ? MS->Mres.data() : nullptr, soff.data(), R,
                       cnorm, verbose))
    return false;
  double tB = now_s();
  if (verbose) fprintf(stderr, "[cons] targets %zu factors %zu gpu %.3f s\n", nnzUpper, nnzTotal, tB - tA);
  parallel_for(nUp, [&](size_t o, int) {
    SMat& A = S[up[o]];
    const float* nv = nval.data() + nzT[o];
    SMat O;
    O.n = A.n;
    O.m = A.m;
    O.rp.assign(A.n + 1, 0);
    for (int i = 0; i < A.n; i++) {
      for (int q = A.rp[i]; q < A.rp[i + 1]; q++) {
        float v = nv[q];
        if (v >= cutoff) {
          O.col.push_back(A.col[q]);
          O.val.push_back(v > 1.0f ? 1.0f : v);
        }
      }
      O.rp[i + 1] = (int)O.col.size();
    }
    A = std::move(O);  // pruning and transposition happen in finish_consistency()
  });
  return true;
}

// ---------------------------------------------------------------- guide tree
struct Tree {
  int N = 0;
  std::vector<int> left, right, parent, nleaf;
  std::vector<double> height;
  int root = 0;
};

static void upgma(const std::vector<double>& dist, int N, Tree& T) {
  T.N = N;
  int tot = 2 * N - 1;
  T.left.assign(tot, -1);
  T.right.assign(tot, -1);
  T.parent.assign(tot, -1);
  T.nleaf.assign(tot, 1);
  T.height.assign(tot, 0.0);
  std::vector<double> D(dist);
  std::vector<int> id(N), active;
  for (int i = 0; i < N; i++) {
    id[i] = i;
    active.push_back(i);
  }
  int next = N;
  while (active.size() > 1) {
    double best = 1e300;
    int bi = -1, bj = -1;
    for (size_t a = 0; a < active.size(); a++)
      for (size_t b = a + 1; b < active.size(); b++) {
        double d = D[(size_t)active[a] * N + active[b]];
        if (d < best) {
          best = d;
          bi = (int)a;
          bj = (int)b;
        }
      }
    int i = active[bi], j = active[bj];
    int ni = T.nleaf[id[i]], nj = T.nleaf[id[j]];
    int nd = next++;
    T.left[nd] = id[i];
    T.right[nd] = id[j];
    T.parent[id[i]] = nd;
    T.parent[id[j]] = nd;
    T.nleaf[nd] = ni + nj;
    T.height[nd] = std::max(best / 2, std::max(T.height[id[i]], T.height[id[j]]));
    for (size_t a = 0; a < active.size(); a++) {
      int k = active[a];
      if (k == i || k == j) continue;
      double d = (D[(size_t)i * N + k] * ni + D[(size_t)j * N + k] * nj) / (ni + nj);
      D[(size_t)i * N + k] = D[(size_t)k * N + i] = d;
    }
    id[i] = nd;
    active.erase(active.begin() + bj);
  }
  T.root = id[active[0]];
}

static void tree_weights(const Tree& T, std::vector<float>& w) {
  int N = T.N;
  w.assign(N, 1.0f);
  if (N < 3) return;
  std::vector<double> ww(N, 0.0);
  double sum = 0;
  for (int i = 0; i < N; i++) {
    int nd = i;
    double s = 0;
    while (T.parent[nd] >= 0) {
      int p = T.parent[nd];
      s += (T.height[p] - T.height[nd]) / T.nleaf[nd];
      nd = p;
    }
    ww[i] = s;
    sum += s;
  }
  if (!(sum > 1e-9)) return;
  double pw = P("wpow"), s2 = 0;
  for (int i = 0; i < N; i++) {
    ww[i] = pow(ww[i] * N / sum, pw);
    s2 += ww[i];
  }
  // floor at 2 % of the mean so that no sequence loses all influence (exact duplicates)
  double s3 = 0;
  for (int i = 0; i < N; i++) {
    ww[i] = std::max(ww[i] * N / s2, 0.02);
    s3 += ww[i];
  }
  for (int i = 0; i < N; i++) w[i] = (float)(ww[i] * N / s3);
}

// ---------------------------------------------------------------- profile alignment
struct AlnCtx {
  int N;
  const std::vector<SMat>* S;
  const std::vector<int>* len;
  std::vector<float> w;                // pair weights use w[x]*w[y]
  std::vector<std::vector<int>> col;   // residue -> column
  std::vector<float> Sm, D0, D1;
  std::vector<uint8_t> tb;
};

// Aligns group A (LA columns) with group B (LB columns); updates ctx.col in
// place and returns the merged number of columns.
static int align_groups(AlnCtx& C, const std::vector<int>& A, int LA, const std::vector<int>& B, int LB,
                        double* scoreOut = nullptr) {
  const int N = C.N;
  const size_t W = (size_t)LB;
  if (LA == 0 || LB == 0) {
    // nothing to align: B's columns (if any) follow A's
    if (LA > 0 || LB == 0) {
      for (int y : B)
        for (int& c : C.col[y]) c += LA;
    }
    return LA + LB;
  }
  std::vector<float>& Sm = C.Sm;
  Sm.assign((size_t)LA * LB, 0.0f);
  // accumulate pair posteriors into the column-pair score matrix
  {
    // parallel over members of A in chunks of rows is unsafe (shared rows), so
    // parallelise over column ranges of A instead when the problem is large
    size_t work = A.size() * B.size();
    auto body = [&](int c1lo, int c1hi) {
      for (int x : A) {
        const std::vector<int>& cx = C.col[x];
        const int nx = (int)cx.size();
        if (nx == 0) continue;
        // rows of x whose column is in [c1lo, c1hi)
        int ib = (int)(std::lower_bound(cx.begin(), cx.end(), c1lo) - cx.begin());
        int ie = (int)(std::lower_bound(cx.begin(), cx.end(), c1hi) - cx.begin());
        if (ib >= ie) continue;
        for (int y : B) {
          const SMat& M = (*C.S)[(size_t)x * N + y];
          if (M.col.empty()) continue;
          const float wt = C.w[x] * C.w[y];
          const int* cy = C.col[y].data();
          for (int i = ib; i < ie; i++) {
            float* row = &Sm[(size_t)cx[i] * W];
            for (int q = M.rp[i]; q < M.rp[i + 1]; q++) row[cy[M.col[q]]] += wt * M.val[q];
          }
        }
      }
    };
    if (work >= 64 && g_threads > 1) {
      int nch = g_threads * 4;
      if (nch > LA) nch = LA;
      parallel_for((size_t)nch, [&](size_t ch, int) {
        int lo = (int)((long long)LA * ch / nch), hi = (int)((long long)LA * (ch + 1) / nch);
        body(lo, hi);
      });
    } else {
      body(0, LA);
    }
  }
  // DP
  std::vector<uint8_t>& tb = C.tb;
  tb.resize((size_t)(LA + 1) * (LB + 1));
  std::vector<float>& D0 = C.D0;
  std::vector<float>& D1 = C.D1;
  D0.assign(LB + 1, 0.0f);
  D1.assign(LB + 1, 0.0f);
  float* prev = D0.data();
  float* cur = D1.data();
  for (int j = 0; j <= LB; j++) tb[j] = 2;
  for (int i = 1; i <= LA; i++) {
    uint8_t* t = &tb[(size_t)i * (LB + 1)];
    const float* s = &Sm[(size_t)(i - 1) * W];
    cur[0] = 0.0f;
    t[0] = 1;
    for (int j = 1; j <= LB; j++) {
      // ties prefer the diagonal: unsupported residues are stacked compactly, which keeps
      // the alignment (and every later DP) short; measured accuracy is unchanged
      float best = prev[j - 1] + s[j - 1];
      const float up = prev[j], lf = cur[j - 1];
      uint8_t b = 0;
      if (up > best) {
        best = up;
        b = 1;
      }
      if (lf > best) {
        best = lf;
        b = 2;
      }
      cur[j] = best;
      t[j] = b;
    }
    std::swap(prev, cur);
  }
  if (scoreOut) *scoreOut = prev[LB];
  // traceback
  std::vector<int> mapA(LA), mapB(LB);
  {
    int i = LA, j = LB;
    std::vector<uint8_t> ops;
    ops.reserve(LA + LB);
    while (i > 0 || j > 0) {
      uint8_t b = (i == 0) ? 2 : (j == 0) ? 1 : tb[(size_t)i * (LB + 1) + j];
      ops.push_back(b);
      if (b == 0) {
        i--;
        j--;
      } else if (b == 1) {
        i--;
      } else {
        j--;
      }
    }
    int c = 0, ia = 0, jb = 0;
    for (size_t q = ops.size(); q-- > 0;) {
      uint8_t b = ops[q];
      if (b == 0) {
        mapA[ia++] = c;
        mapB[jb++] = c;
      } else if (b == 1) {
        mapA[ia++] = c;
      } else {
        mapB[jb++] = c;
      }
      c++;
    }
    for (int x : A)
      for (int& cc : C.col[x]) cc = mapA[cc];
    for (int y : B)
      for (int& cc : C.col[y]) cc = mapB[cc];
    return c;
  }
}

// compress the columns used by a group to 0..L-1 (in place); returns L
static int project_group(AlnCtx& C, const std::vector<int>& G, int L, std::vector<int>& scratch) {
  scratch.assign(L, -1);
  for (int x : G)
    for (int c : C.col[x]) scratch[c] = 0;
  int k = 0;
  for (int c = 0; c < L; c++)
    if (scratch[c] == 0) scratch[c] = k++;
  for (int x : G)
    for (int& c : C.col[x]) c = scratch[c];
  return k;
}

static void collect_leaves(const Tree& T, int nd, std::vector<int>& out) {
  std::vector<int> stack = {nd};
  while (!stack.empty()) {
    int v = stack.back();
    stack.pop_back();
    if (T.left[v] < 0) {
      out.push_back(v);
    } else {
      stack.push_back(T.left[v]);
      stack.push_back(T.right[v]);
    }
  }
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  if (argc == 4 && strcmp(argv[1], "--pad") == 0) {
    // emergency mode used by run.sh if the aligner itself failed: a valid but unaligned
    // output (rows padded with gaps to equal length)
    std::vector<Seq> ps;
    if (!read_fasta(argv[2], ps) || ps.empty()) return 1;
    size_t L = 0;
    for (const Seq& s : ps) L = std::max(L, s.res.size());
    FILE* pf = fopen(argv[3], "w");
    if (!pf) return 1;
    for (const Seq& s : ps) fprintf(pf, ">%s\n%s%s\n", s.header.c_str(), s.res.c_str(), std::string(L - s.res.size(), '-').c_str());
    return fclose(pf) == 0 ? 0 : 1;
  }
  if (argc < 4) {
    fprintf(stderr, "usage: %s in.fasta out.afa threads [key=value ...]\n", argv[0]);
    return 2;
  }
  double t0 = now_s();
  g_threads = std::max(1, atoi(argv[3]));
  gpu_set_threads(g_threads);
  auto parse_opt = [&](const std::string& kv) {
    size_t eq = kv.find('=');
    if (eq == std::string::npos) return;
    std::string k = kv.substr(0, eq);
    if (g_opt.count(k)) g_opt[k] = atof(kv.c_str() + eq + 1);
    else fprintf(stderr, "unknown option %s\n", k.c_str());
  };
  if (const char* e = getenv("PWEAVE_OPTS")) {
    std::istringstream is(e);
    std::string tok;
    while (is >> tok) parse_opt(tok);
  }
  for (int a = 4; a < argc; a++) parse_opt(argv[a]);
  const int verbose = (int)P("verbose");

  std::vector<Seq> seqs;
  if (!read_fasta(argv[1], seqs) || seqs.empty()) {
    fprintf(stderr, "cannot read sequences from %s\n", argv[1]);
    return 1;
  }
  const int N = (int)seqs.size();
  std::vector<int> len(N);
  std::vector<int> soff(N);
  std::vector<uint8_t> codes;
  for (int i = 0; i < N; i++) {
    len[i] = (int)seqs[i].res.size();
    soff[i] = (int)codes.size();
    for (char c : seqs[i].res) codes.push_back(res_code(c));
  }
  codes.push_back(0);

  AlnCtx C;
  C.N = N;
  C.col.resize(N);
  for (int i = 0; i < N; i++) {
    C.col[i].resize(len[i]);
    for (int r = 0; r < len[i]; r++) C.col[i][r] = r;
  }
  int L = N == 1 ? len[0] : 0;

  if (N >= 2) {
    // ---------------- pairwise posteriors
    std::vector<Model> models;
    build_models(models);
    set_mix_weights(models);
    const int K = (int)models.size();
    const int combine = (int)P("combine");
    const float cutoff = (float)P("cutoff");
    std::vector<PairJob> jobs;
    std::vector<std::pair<int, int>> jp;
    double work = 0;
    for (int x = 0; x < N; x++)
      for (int y = x + 1; y < N; y++) {
        if (len[x] == 0 || len[y] == 0) continue;
        PairJob J;
        memset(&J, 0, sizeof(J));
        J.xoff = soff[x];
        J.yoff = soff[y];
        J.n = len[x];
        J.m = len[y];
        J.lgE = NEGV;
        if (P("adapt") > 0) {
          double D = std::abs(len[x] - len[y]);
          if (D > 0) J.lgE = (float)log(D / (D + P("adapt")));
        }
        jobs.push_back(J);
        jp.push_back({x, y});
        work += (double)(len[x] + 1) * (len[y] + 1) * K;
      }
    const size_t R = codes.size();
    std::vector<SMat> S((size_t)N * N);
    std::vector<float> mea(jobs.size(), 0.0f);
    const int profPasses = N >= 3 ? (int)P("profpass") : 0;
    int gpuMode = (int)P("gpu");
    const bool useGpu = gpuMode == 1 || (gpuMode < 0 && work * (1 + profPasses) >= P("gpumin"));
    bool gpuUsed = false, gpuFailed = false;
    double tPairs = 0, tCons = 0;

    auto run_pairs = [&](const float* F, const float* G) {
      double ta = now_s();
      std::vector<std::vector<Entry>> ents(jobs.size());
      std::vector<char> status(jobs.size(), 0);
      mea.assign(jobs.size(), 0.0f);
      if (useGpu && !gpuFailed && !jobs.empty()) {
        bool ok = gpu_run(models.data(), K, combine, codes.data(), R, F, G, jobs, cutoff, ents, mea, status,
                          (int)P("maxblock"), (int)P("ocap"), verbose);
        if (!ok) {
          gpuFailed = true;
          ents.assign(jobs.size(), std::vector<Entry>());
          status.assign(jobs.size(), 0);
          mea.assign(jobs.size(), 0.0f);
        } else {
          gpuUsed = true;
          // pairs whose sparse output list overflowed: once more on the GPU with the guaranteed
          // capacity (the RMS of two row-stochastic posteriors has at most 142 cells >= 0.01 per row)
          std::vector<size_t> redo;
          for (size_t p = 0; p < jobs.size(); p++)
            if (!status[p]) redo.push_back(p);
          if (!redo.empty()) {
            std::vector<PairJob> sj;
            for (size_t p : redo) sj.push_back(jobs[p]);
            std::vector<std::vector<Entry>> se;
            std::vector<float> sm;
            std::vector<char> ss;
            int big = (int)std::ceil(1.5 / std::max(1e-4f, cutoff));
            if (gpu_run(models.data(), K, combine, codes.data(), R, F, G, sj, cutoff, se, sm, ss, (int)P("maxblock"),
                        big, verbose)) {
              for (size_t q = 0; q < redo.size(); q++)
                if (ss[q]) {
                  ents[redo[q]] = std::move(se[q]);
                  mea[redo[q]] = sm[q];
                  status[redo[q]] = 1;
                }
            }
            if (verbose) fprintf(stderr, "[pairs] %zu pairs redone with large output capacity\n", redo.size());
          }
        }
      }
      {
        std::vector<size_t> todo;
        for (size_t p = 0; p < jobs.size(); p++)
          if (!status[p]) todo.push_back(p);
        std::vector<Work> ws(g_threads);
        // largest first for better load balance
        std::sort(todo.begin(), todo.end(), [&](size_t a, size_t b) {
          return (long long)jobs[a].n * jobs[a].m > (long long)jobs[b].n * jobs[b].m;
        });
        auto one = [&](size_t q, int tid) {
          size_t p = todo[q];
          const PairJob& J = jobs[p];
          cpu_pair(models.data(), K, combine, codes.data() + J.xoff, J.n, codes.data() + J.yoff, J.m,
                   F ? F + (size_t)J.xoff * NPROF : nullptr, G ? G + (size_t)J.yoff * NPROF : nullptr, R * NPROF,
                   J.lgE, cutoff, ents[p], mea[p], ws[tid]);
        };
        // pairs whose DP matrices exceed ~1.6 GB run one at a time to bound the memory
        size_t nHuge = 0;
        while (nHuge < todo.size() && (double)(jobs[todo[nHuge]].n + 1) * (jobs[todo[nHuge]].m + 1) > 2.0e8) nHuge++;
        for (size_t q = 0; q < nHuge; q++) one(q, 0);
        if (nHuge > 0) {
          std::vector<float>().swap(ws[0].FM);
          std::vector<float>().swap(ws[0].PO);
        }
        parallel_for(todo.size() - nHuge, [&](size_t q, int tid) { one(q + nHuge, tid); });
        if (verbose)
          fprintf(stderr, "[pairs] %zu pairs, gpu=%d, cpu-done=%zu\n", jobs.size(), (int)(useGpu && !gpuFailed),
                  todo.size());
      }
      for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++) {
          SMat& A = S[(size_t)x * N + y];
          A.n = len[x];
          A.m = len[y];
          A.rp.assign(len[x] + 1, 0);
          A.col.clear();
          A.val.clear();
        }
      parallel_for(jobs.size(), [&](size_t p, int) {
        int x = jp[p].first, y = jp[p].second;
        build_smat(S[(size_t)x * N + y], len[x], len[y], ents[p]);
        transpose(S[(size_t)x * N + y], S[(size_t)y * N + x]);
        std::vector<Entry>().swap(ents[p]);
      });
      tPairs += now_s() - ta;
    };

    Tree T;
    std::vector<float> w(N, 1.0f);
    auto tree_and_consistency = [&](bool firstPass) {
      double ta = now_s();
      double sigma = 1.0;  // cumulative shrinkage of the posterior mass (cscale=1)
      // guide tree and weights
      std::vector<double> dist((size_t)N * N, 0.0);
      for (size_t p = 0; p < jobs.size(); p++) {
        int x = jp[p].first, y = jp[p].second;
        double d = 1.0 - mea[p] / std::min(len[x], len[y]);
        if (d < 0) d = 0;
        dist[(size_t)x * N + y] = dist[(size_t)y * N + x] = d;
      }
      for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
          if (x != y && (len[x] == 0 || len[y] == 0)) dist[(size_t)x * N + y] = 1.0;
      upgma(dist, N, T);
      w.assign(N, 1.0f);
      if ((int)P("weighted")) tree_weights(T, w);
      // consistency transformation
      int reps = (firstPass && profPasses > 0 && P("reps1") >= 0) ? (int)P("reps1") : (int)P("reps");
      if (verbose) {
        double tot = 0, minl = 0;
        for (size_t p = 0; p < jobs.size(); p++) {
          for (float v : S[(size_t)jp[p].first * N + jp[p].second].val) tot += v;
          minl += std::min(len[jp[p].first], len[jp[p].second]);
        }
        fprintf(stderr, "[mass] raw: aligned fraction %.4f\n", tot / std::max(1.0, minl));
      }
      if (N >= 3)
        for (int r = 0; r < reps; r++) {
          bool done = false;
          const double trep = now_s();
          // cscale: 0 classic (absolute cutoff); 1 cutoffs follow the global shrinkage of the
          // posterior mass (no information is lost to the cutoff when many third sequences dilute
          // the sums); 2 values are rescaled to restore the global mass
          const int cscale = (int)P("cscale");
          const float tau = (float)P("ctau") * (cscale == 1 ? (float)sigma : 1.0f);
          Masses MS;
          const int cnorm = (int)P("cnorm");
          const bool cn = cnorm != 0;
          if (cn) compute_masses(S, N, soff, R, w, MS);
          const double massBefore = cscale ? upper_mass(S, N) : 0.0;
          const float floorCut = cscale ? cutoff * (float)sigma * 0.02f : cutoff;
          if (gpuUsed && !gpuFailed && (int)P("gpucons"))
            done = consistency_gpu(S, N, len, w, floorCut, tau, cn ? &MS : nullptr, soff, R, cnorm, verbose);
          if (!done) consistency(S, N, w, floorCut, tau, cn ? &MS : nullptr, soff, cnorm);
          float thr = cutoff, mul = 1.0f;
          if (cscale) {
            const double massAfter = upper_mass(S, N);
            const double ratio = (massBefore > 0 && massAfter > 0) ? std::min(1.0, massAfter / massBefore) : 1.0;
            if (cscale == 1) {
              sigma *= ratio;
              thr = cutoff * (float)sigma;
            } else {
              mul = (float)(1.0 / ratio);
            }
            if (verbose) fprintf(stderr, "[cons] rep %d mass ratio %.4f sigma %.5f\n", r, ratio, sigma);
          }
          double tf = now_s();
          finish_consistency(S, N, thr, mul);
          if (verbose) fprintf(stderr, "[cons] rep %d total %.3f s (finish %.3f s)\n", r, now_s() - trep, now_s() - tf);
        }
      tCons += now_s() - ta;
    };

    run_pairs(nullptr, nullptr);
    const int profComb = (int)P("prof_comb");
    std::vector<SMat> S1;      // raw first-pass posteriors (x<y only), kept for the combination
    std::vector<float> mea1;
    if (profPasses > 0 && profComb > 0) {
      S1.resize(jobs.size());
      for (size_t p = 0; p < jobs.size(); p++) S1[p] = S[(size_t)jp[p].first * N + jp[p].second];
      mea1 = mea;
    }
    tree_and_consistency(true);

    // ---------------- profile passes: re-score every pair with per-residue
    // profiles collected from the (consistency-transformed) posteriors
    for (int ps = 0; ps < profPasses; ps++) {
      std::vector<float> F(R * NPROF, 0.0f), G((size_t)K * R * NPROF, 0.0f);
      const float selfW = (float)P("prof_self"), mixW = (float)P("prof_mix");
      const int pmode = (int)P("prof_mode");
      for (int k = 0; k < K; k++) {
        models[k].t.pscale = (float)P("prof_beta");
        models[k].t.pmode = pmode;
      }
      auto add_code = [](float* f, int c, float v) {
        if (c < 20) f[c] += v;
        else if (c == 20) { f[3] += 0.5f * v; f[2] += 0.5f * v; }
        else if (c == 21) { f[6] += 0.5f * v; f[5] += 0.5f * v; }
        else for (int a = 0; a < 20; a++) f[a] += 0.05f * v;
      };
      parallel_for((size_t)N, [&](size_t xi, int) {
        int x = (int)xi;
        for (int i = 0; i < len[x]; i++) add_code(&F[((size_t)soff[x] + i) * NPROF], codes[soff[x] + i], selfW * w[x]);
        for (int y = 0; y < N; y++) {
          if (y == x) continue;
          const SMat& A = S[(size_t)x * N + y];
          if (A.col.empty()) continue;
          const float wy = mixW * w[y];
          const uint8_t* cy = codes.data() + soff[y];
          for (int i = 0; i < len[x]; i++) {
            float* f = &F[((size_t)soff[x] + i) * NPROF];
            for (int q = A.rp[i]; q < A.rp[i + 1]; q++) add_code(f, cy[A.col[q]], wy * A.val[q]);
          }
        }
        for (int i = 0; i < len[x]; i++) {
          float* f = &F[((size_t)soff[x] + i) * NPROF];
          float s = 0;
          for (int a = 0; a < 20; a++) s += f[a];
          if (s > 0)
            for (int a = 0; a < 20; a++) f[a] /= s;
          for (int k = 0; k < K; k++) {
            float* g = &G[((size_t)k * R + soff[x] + i) * NPROF];
            for (int a = 0; a < 20; a++) {
              float t = 0;
              for (int b = 0; b < 20; b++) t += (pmode ? models[k].sub[a][b] : expf(models[k].sub[a][b])) * f[b];
              g[a] = t;
            }
          }
        }
      });
      run_pairs(F.data(), G.data());
      if (profComb > 0) {
        const float wb = (float)P("prof_w"), wa = 1.0f - wb;
        parallel_for(jobs.size(), [&](size_t p, int) {
          int x = jp[p].first, y = jp[p].second;
          SMat O;
          combine_smat(S1[p], S[(size_t)x * N + y], O, profComb, wa, wb, cutoff);
          S[(size_t)x * N + y] = std::move(O);
          transpose(S[(size_t)x * N + y], S[(size_t)y * N + x]);
          mea[p] = wa * mea1[p] + wb * mea[p];
        });
      }
      tree_and_consistency(false);
    }
    double t1 = t0 + 0, t2 = t0 + tPairs, t3 = t2 + tCons;
    (void)t1;

    // ---------------- progressive alignment
    C.S = &S;
    C.len = &len;
    C.w = (int)P("wprof") ? w : std::vector<float>(N, 1.0f);
    std::vector<int> nodeL(2 * N - 1, 0);
    std::vector<std::vector<int>> members(2 * N - 1);
    for (int i = 0; i < N; i++) {
      nodeL[i] = len[i];
      members[i] = {i};
    }
    for (int nd = N; nd < 2 * N - 1; nd++) {  // children are always created before parents
      int a = T.left[nd], b = T.right[nd];
      nodeL[nd] = align_groups(C, members[a], nodeL[a], members[b], nodeL[b]);
      members[nd] = members[a];
      members[nd].insert(members[nd].end(), members[b].begin(), members[b].end());
      std::vector<int>().swap(members[a]);
      std::vector<int>().swap(members[b]);
    }
    L = nodeL[2 * N - 2];
    double t4 = now_s();

    // ---------------- iterative refinement
    if (N >= 3) {
      std::vector<int> scratch;
      std::vector<int> G1, G2;
      std::vector<char> in1(N);
      auto do_split = [&]() {
        if (G1.empty() || G2.empty()) return;
        int L1 = project_group(C, G1, L, scratch);
        int L2 = project_group(C, G2, L, scratch);
        L = align_groups(C, G1, L1, G2, L2);
      };
      int treeRounds = (int)P("treeref");
      for (int round = 0; round < treeRounds; round++) {
        for (int nd = 0; nd < 2 * N - 2; nd++) {
          if (T.parent[nd] == T.root && nd == T.right[T.root]) continue;  // same split as its sibling
          G1.clear();
          G2.clear();
          collect_leaves(T, nd, G1);
          std::fill(in1.begin(), in1.end(), 0);
          for (int x : G1) in1[x] = 1;
          for (int x = 0; x < N; x++)
            if (!in1[x]) G2.push_back(x);
          do_split();
        }
      }
      int iters = (int)P("refine");
      std::mt19937 rng((unsigned)P("seed"));
      for (int it = 0; it < iters; it++) {
        G1.clear();
        G2.clear();
        for (int x = 0; x < N; x++) {
          if (rng() & 1) G1.push_back(x);
          else G2.push_back(x);
        }
        do_split();
      }
    }
    double t5 = now_s();
    if (verbose)
      fprintf(stderr, "[time] N=%d gpu=%d pairs %.3f tree+cons %.3f prog %.3f refine %.3f total %.3f\n", N,
              (int)gpuUsed, tPairs, tCons, t4 - t3, t5 - t4, t5 - t0);
  }

  // ---------------- output
  std::string out;
  for (int i = 0; i < N; i++) {
    std::string row(L, '-');
    for (int r = 0; r < len[i]; r++) row[C.col[i][r]] = seqs[i].res[r];
    out += ">";
    out += seqs[i].header;
    out += "\n";
    out += row;
    out += "\n";
  }
  FILE* f = fopen(argv[2], "w");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", argv[2]);
    return 1;
  }
  size_t wr = fwrite(out.data(), 1, out.size(), f);
  if (fclose(f) != 0 || wr != out.size()) {
    fprintf(stderr, "write error on %s\n", argv[2]);
    return 1;
  }
  // the output is complete: skip destructors and the CUDA context teardown (~0.1 s)
  fflush(nullptr);
  _exit(0);
}
