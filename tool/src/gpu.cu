// CUDA part: batched pairwise posterior matrices.
// One thread block per sequence pair; the block sweeps the DP matrix in
// anti-diagonal order (all cells of a diagonal are independent), forward then
// backward for each model of the ensemble, accumulates the match posteriors,
// emits the cells above the cutoff into a per-pair sparse list (atomic
// counter) and finally runs a maximum-expected-accuracy sweep whose score is
// used for the guide-tree distances.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <thread>
#include <cstdlib>
#include <chrono>
#include <vector>
#include "dp.h"

#ifndef OCAP_PER_RES
#define OCAP_PER_RES 24  // sparse output capacity per residue of the shorter sequence
#endif

__global__ void pair_kernel(const PairJob* jobs, const uint8_t* seqs, const float* F, const float* G,
                            long long nRes, const Model* models, int K, int combine, float* fmbuf, float* pobuf, float* roll, Entry* out,
                            int* outcnt, float* meaout, float cutoff) {
  const int p = blockIdx.x, tid = threadIdx.x, B = blockDim.x;
  const PairJob J = jobs[p];
  const int n = J.n, m = J.m, st = n + 1;
  const uint8_t* x = seqs + J.xoff;
  const uint8_t* y = seqs + J.yoff;
  float* FM = fmbuf + J.moff;
  float* PO = pobuf + J.moff;
  float* R = roll + J.roff;
  Entry* O = out + J.ooff;
  __shared__ float sZ;
  const long long rst = (long long)NSTATE * st;
  for (int k = 0; k < K; k++) {
    Emit E;
    E.sub = models[k].sub;
    E.x = x;
    E.y = y;
    E.fx = F ? F + (long long)J.xoff * NPROF : nullptr;
    E.gy = F ? G + ((long long)k * nRes + J.yoff) * NPROF : nullptr;
    E.pscale = models[k].t.pscale;
    E.pmode = models[k].t.pmode;
    const Trans T = eff_trans(models[k].t, J.lgE);
    const float mixw = T.mixw;
    long long off = 0;
    for (int d = 0; d <= n + m; d++) {
      const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
      float* cur = R + (d % 3) * rst;
      const float* p1 = R + ((d + 2) % 3) * rst;
      const float* p2 = R + ((d + 1) % 3) * rst;
      for (int i = lo + tid; i <= hi; i += B) {
        fwd_cell(E, T, n, m, i, d - i, p1, p2, cur, st);
        FM[off + (i - lo)] = cur[i];
      }
      off += hi - lo + 1;
      __syncthreads();
    }
    if (tid == 0) sZ = final_Z(T, R + ((n + m) % 3) * rst, st, n);
    __syncthreads();
    const float Z = sZ;
    for (int d = n + m; d >= 0; d--) {
      const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
      off -= hi - lo + 1;
      float* cur = R + (d % 3) * rst;
      const float* n1 = R + ((d + 1) % 3) * rst;
      const float* n2 = R + ((d + 2) % 3) * rst;
      for (int i = lo + tid; i <= hi; i += B) {
        const int j = d - i;
        bwd_cell(E, T, n, m, i, j, n1, n2, cur, st);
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
          if (acc >= cutoff) {
            int q = atomicAdd(&outcnt[p], 1);
            if (q < J.ocap) {
              O[q].i = i;
              O[q].j = j;
              O[q].v = acc;
            }
          }
        }
        PO[idx] = acc;
      }
      __syncthreads();
    }
  }
  // maximum expected accuracy score
  {
    long long off = 0;
    for (int d = 0; d <= n + m; d++) {
      const int lo = d > m ? d - m : 0, hi = d < n ? d : n;
      float* cur = R + (long long)(d % 3) * st;
      const float* p1 = R + (long long)((d + 2) % 3) * st;
      const float* p2 = R + (long long)((d + 1) % 3) * st;
      for (int i = lo + tid; i <= hi; i += B) cur[i] = mea_cell(i, d - i, p1, p2, PO[off + (i - lo)]);
      off += hi - lo + 1;
      __syncthreads();
    }
    if (tid == 0) meaout[p] = R[(long long)((n + m) % 3) * st + n];
  }
}

// Packs the per-pair sparse lists (which sit in over-provisioned regions) into one dense
// array so that only the entries actually produced are copied back to the host.
__global__ void compact_kernel(const PairJob* jobs, const int* cnt, const long long* dst, const Entry* out,
                               Entry* dense) {
  const int p = blockIdx.x;
  const int c = cnt[p];
  if (c > jobs[p].ocap) return;  // overflowed list: dropped, the pair is recomputed
  const Entry* src = out + jobs[p].ooff;
  Entry* d = dense + dst[p];
  for (int i = threadIdx.x; i < c; i += blockDim.x) d[i] = src[i];
}

static int g_host_threads = 1;
void gpu_set_threads(int t) { g_host_threads = t < 1 ? 1 : t; }

static double wall_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool g_tried = false, g_ok = false;

bool gpu_init() {
  if (g_tried) return g_ok;
  g_tried = true;
  int nd = 0;
  if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) return false;
  if (cudaSetDevice(0) != cudaSuccess) return false;
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return false;
  g_ok = true;
  return true;
}

#define CK(call)                                                                  \
  do {                                                                            \
    cudaError_t e_ = (call);                                                      \
    if (e_ != cudaSuccess) {                                                      \
      if (verbose) fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      ok = false;                                                                 \
      goto done;                                                                  \
    }                                                                             \
  } while (0)

bool gpu_run(const Model* models, int K, int combine, const uint8_t* seqs, size_t seqbytes, const float* F,
             const float* G, std::vector<PairJob>& jobs, float cutoff, std::vector<std::vector<Entry>>& out,
             std::vector<float>& mea, std::vector<char>& status, int maxBlock, int ocapPerRes, int verbose) {
  if (!gpu_init()) return false;
  const size_t nj = jobs.size();
  out.assign(nj, std::vector<Entry>());
  mea.assign(nj, 0.0f);
  status.assign(nj, 0);
  if (nj == 0) return true;
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return false;
  const size_t hard = (size_t)(fr * 0.6);  // a single pair may use up to this much
  size_t budget = hard;
  const size_t cap = (size_t)6 << 30;      // normal batch size; also bounds the host staging buffers
  if (budget > cap) budget = cap;

  // batch layout
  struct Batch { size_t b, e; long long cells, roll, ocap; int maxd; };
  std::vector<Batch> batches;
  {
    Batch cur = {0, 0, 0, 0, 0, 0};
    size_t bytes = 0;
    for (size_t p = 0; p < nj; p++) {
      PairJob& J = jobs[p];
      long long cells = (long long)(J.n + 1) * (J.m + 1);
      long long roll = 3LL * NSTATE * (J.n + 1);
      int mn = J.n < J.m ? J.n : J.m;
      long long oc = (long long)(ocapPerRes > 0 ? ocapPerRes : OCAP_PER_RES) * mn + 64;
      if (oc > (long long)J.n * J.m) oc = (long long)J.n * J.m;
      J.ocap = (int)oc;
      size_t need = (size_t)cells * 8 + (size_t)roll * 4 + 2 * (size_t)oc * sizeof(Entry);
      if (need > hard) { J.ocap = -1; continue; }  // too large for the GPU: CPU fallback
      if (bytes + need > budget && cur.e > cur.b) {
        batches.push_back(cur);
        cur = {p, p, 0, 0, 0, 0};
        bytes = 0;
      }
      if (cur.e == cur.b) cur.b = p;
      J.moff = cur.cells;
      J.roff = cur.roll;
      J.ooff = cur.ocap;
      cur.cells += cells;
      cur.roll += roll;
      cur.ocap += oc;
      if (mn + 1 > cur.maxd) cur.maxd = mn + 1;
      cur.e = p + 1;
      bytes += need;
    }
    if (cur.e > cur.b) batches.push_back(cur);
  }
  long long mxCells = 0, mxRoll = 0, mxOcap = 0;
  size_t mxJobs = 0;
  for (auto& b : batches) {
    if (b.cells > mxCells) mxCells = b.cells;
    if (b.roll > mxRoll) mxRoll = b.roll;
    if (b.ocap > mxOcap) mxOcap = b.ocap;
    if (b.e - b.b > mxJobs) mxJobs = b.e - b.b;
  }
  if (batches.empty()) return true;

  bool ok = true;
  double tKernel = 0, tCopy = 0;
  const double tp0 = wall_s();
  PairJob* dJobs = nullptr;
  uint8_t* dSeqs = nullptr;
  Model* dModels = nullptr;
  float *dFM = nullptr, *dPO = nullptr, *dRoll = nullptr, *dMea = nullptr, *dF = nullptr, *dG = nullptr;
  Entry *dOut = nullptr, *dDense = nullptr;
  long long* dDst = nullptr;
  std::vector<long long> hDst;
  int* dCnt = nullptr;
  Entry* hOut = nullptr;  // uninitialised staging buffer
  std::vector<int> hCnt;
  std::vector<float> hMea;
  std::vector<PairJob> hJobs;
  CK(cudaMalloc(&dJobs, mxJobs * sizeof(PairJob)));
  CK(cudaMalloc(&dSeqs, seqbytes + 16));
  CK(cudaMalloc(&dModels, K * sizeof(Model)));
  CK(cudaMalloc(&dFM, (size_t)mxCells * 4));
  CK(cudaMalloc(&dPO, (size_t)mxCells * 4));
  CK(cudaMalloc(&dRoll, (size_t)mxRoll * 4));
  CK(cudaMalloc(&dMea, mxJobs * 4));
  CK(cudaMalloc(&dOut, (size_t)(mxOcap + 1) * sizeof(Entry)));
  CK(cudaMalloc(&dDense, (size_t)(mxOcap + 1) * sizeof(Entry)));
  CK(cudaMalloc(&dDst, mxJobs * sizeof(long long)));
  hDst.resize(mxJobs + 1);
  CK(cudaMalloc(&dCnt, mxJobs * 4));
  CK(cudaMemcpy(dSeqs, seqs, seqbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dModels, models, K * sizeof(Model), cudaMemcpyHostToDevice));
  if (F && G) {
    CK(cudaMalloc(&dF, seqbytes * NPROF * 4));
    CK(cudaMalloc(&dG, (size_t)K * seqbytes * NPROF * 4));
    CK(cudaMemcpy(dF, F, seqbytes * NPROF * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dG, G, (size_t)K * seqbytes * NPROF * 4, cudaMemcpyHostToDevice));
  }
  hOut = (Entry*)malloc((size_t)(mxOcap + 1) * sizeof(Entry));
  if (!hOut) {
    ok = false;
    goto done;
  }
  hCnt.resize(mxJobs);
  hMea.resize(mxJobs);
  for (auto& b : batches) {
    size_t nb = 0;
    hJobs.clear();
    std::vector<size_t> ids;
    for (size_t p = b.b; p < b.e; p++)
      if (jobs[p].ocap >= 0) {
        hJobs.push_back(jobs[p]);
        ids.push_back(p);
      }
    nb = hJobs.size();
    if (nb == 0) continue;
    int B = (b.maxd + 31) / 32 * 32;
    // blocks of 1024 threads exceed the per-block register budget of this kernel
    int mb = maxBlock > 0 ? maxBlock : (nb >= 2048 ? 256 : 512);
    if (B > mb) B = mb;
    if (B < 32) B = 32;
    CK(cudaMemcpy(dJobs, hJobs.data(), nb * sizeof(PairJob), cudaMemcpyHostToDevice));
    CK(cudaMemset(dCnt, 0, nb * 4));
    for (;;) {
      pair_kernel<<<(unsigned)nb, B>>>(dJobs, dSeqs, dF, dG, (long long)seqbytes, dModels, K, combine, dFM, dPO,
                                       dRoll, dOut, dCnt, dMea, cutoff);
      cudaError_t le = cudaGetLastError();
      if (le == cudaSuccess) break;
      if (B > 32) {  // launch rejected (resources): retry with smaller blocks
        B /= 2;
        continue;
      }
      CK(le);
    }
    const double tk0 = wall_s();
    CK(cudaDeviceSynchronize());
    const double tk1 = wall_s();
    tKernel += tk1 - tk0;
    CK(cudaMemcpy(hCnt.data(), dCnt, nb * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hMea.data(), dMea, nb * 4, cudaMemcpyDeviceToHost));
    {
      long long total = 0;
      for (size_t q = 0; q < nb; q++) {
        hDst[q] = total;
        if (hCnt[q] <= hJobs[q].ocap) total += hCnt[q];
      }
      hDst[nb] = total;
      CK(cudaMemcpy(dDst, hDst.data(), nb * sizeof(long long), cudaMemcpyHostToDevice));
      compact_kernel<<<(unsigned)nb, 128>>>(dJobs, dCnt, dDst, dOut, dDense);
      CK(cudaGetLastError());
      CK(cudaMemcpy(hOut, dDense, (size_t)total * sizeof(Entry), cudaMemcpyDeviceToHost));
      // unpack into the per-pair vectors (threaded)
      int nt = g_host_threads;
      if ((size_t)nt > nb) nt = (int)nb;
      auto work = [&](int t) {
        for (size_t q = t; q < nb; q += nt) {
          if (hCnt[q] > hJobs[q].ocap) continue;  // overflow: left for the caller
          size_t p = ids[q];
          out[p].assign(hOut + hDst[q], hOut + hDst[q] + hCnt[q]);
          mea[p] = hMea[q];
          status[p] = 1;
        }
      };
      if (nt <= 1) {
        work(0);
      } else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) th.emplace_back(work, t);
        for (auto& x : th) x.join();
      }
    }
    tCopy += wall_s() - tk1;
    if (verbose) fprintf(stderr, "[gpu] batch %zu jobs, block %d, cells %lld\n", nb, B, b.cells);
  }
  if (verbose)
    fprintf(stderr, "[gpu] pairs: total %.3f s, kernels %.3f s, download+unpack %.3f s\n", wall_s() - tp0, tKernel,
            tCopy);
done:
  free(hOut);
  cudaFree(dDense);
  cudaFree(dDst);
  cudaFree(dF);
  cudaFree(dG);
  cudaFree(dJobs);
  cudaFree(dSeqs);
  cudaFree(dModels);
  cudaFree(dFM);
  cudaFree(dPO);
  cudaFree(dRoll);
  cudaFree(dMea);
  cudaFree(dOut);
  cudaFree(dCnt);
  return ok;
}

// ------------------------------------------------------------------------
// Consistency transformation on the GPU.
// All sparse posterior matrices (both orientations of every pair) live in one
// CSR pool.  One thread block per unordered pair (x,y); each thread owns whole
// rows i of the pair and accumulates  sum_z w_z * sum_k P_xz(i,k) P_zy(k,j)
// into a private dense scratch row, then gathers the result on the sparsity
// pattern of P_xy.
__global__ void cons_kernel(const int* pairs, const long long* woff, int N, const int* len, const int* rpOffT,
                            const int* rpT, const int* colT, const float* valT, const int* rpOff, const int* rp,
                            const int* col, const float* val, const float* w, float* W, float* nval, float inv,
                            const float* mass, const float* Mres, const int* soff, int cnorm) {
  const int p = blockIdx.x, tid = threadIdx.x, B = blockDim.x;
  const int x = pairs[2 * p], y = pairs[2 * p + 1];
  const int n = len[x], m = len[y];
  const int* rpXY = rpT + rpOffT[(long long)x * N + y];
  float* Wp = W + woff[p];
  const float wxy = w[x] + w[y];
  for (int i = tid; i < n; i += B) {
    const int b0 = rpXY[i], e0 = rpXY[i + 1];
    if (b0 == e0) continue;
    float* Wr = Wp + (long long)i * m;
    for (int q = b0; q < e0; q++) Wr[colT[q]] = 0.0f;
    for (int z = 0; z < N; z++) {
      if (z == x || z == y) continue;
      const int* rpXZ = rp + rpOff[(long long)x * N + z];
      const int qb = rpXZ[i], qe = rpXZ[i + 1];
      if (qb == qe) continue;
      const int* rpZY = rp + rpOff[(long long)z * N + y];
      const float wz = w[z];
      for (int q = qb; q < qe; q++) {
        const int k = col[q];
        const float v1 = val[q] * wz;
        const int rb = rpZY[k], re = rpZY[k + 1];
        for (int r = rb; r < re; r++) Wr[col[r]] += v1 * val[r];
      }
    }
    if (mass) {
      // evidence-weighted normalisation: a third sequence only counts as far as residue i of x
      // (and residue j of y) is aligned to it at all
      const float* mXY = mass + rpOff[(long long)x * N + y];
      const float* mYX = mass + rpOff[(long long)y * N + x];
      const float dx = wxy + Mres[soff[x] + i] - w[y] * mXY[i];
      for (int q = b0; q < e0; q++) {
        const int j = colT[q];
        const float dy = wxy + Mres[soff[y] + j] - w[x] * mYX[j];
        const float den = cnorm == 2 ? (dx > dy ? dx : dy) : (cnorm == 3 ? 0.5f * (dx + dy) : sqrtf(dx * dy));
        nval[q] = (wxy * valT[q] + Wr[j]) / den;
      }
    } else {
      for (int q = b0; q < e0; q++) nval[q] = (wxy * valT[q] + Wr[colT[q]]) * inv;
    }
  }
}

bool gpu_consistency(int N, const int* len, const int* rpOffT, const int* rpT, size_t nrpT, const int* colT,
                     const float* valT, size_t nnzUpper, const int* rpOff, const int* rp, size_t nrp, const int* col,
                     const float* val, size_t nnzTotal, const float* w, float inv, float* nval, const float* mass,
                     const float* Mres, const int* soff, size_t nRes, int cnorm, int verbose) {
  if (!gpu_init()) return false;
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return false;
  size_t fixed = (size_t)N * N * 8 + (2 * nrp + nrpT + nRes) * 4 + nnzTotal * 8 + nnzUpper * 12 + (size_t)N * 8 + (size_t)N * N * 12;
  if (fixed + ((size_t)64 << 20) > (size_t)(fr * 0.6)) return false;
  size_t budget = (size_t)(fr * 0.6) - fixed;
  const size_t cap = (size_t)12 << 30;
  if (budget > cap) budget = cap;
  // batches of unordered pairs limited by the dense scratch
  std::vector<int> pairs;
  std::vector<long long> woff;
  struct CB { size_t b, e; long long cells; int maxn; };
  std::vector<CB> batches;
  {
    CB cur = {0, 0, 0, 0};
    size_t np = 0;
    for (int x = 0; x < N; x++)
      for (int y = x + 1; y < N; y++) {
        long long cells = (long long)len[x] * len[y];
        if ((size_t)cells * 4 > budget) return false;
        if ((size_t)(cur.cells + cells) * 4 > budget && cur.e > cur.b) {
          batches.push_back(cur);
          cur = {np, np, 0, 0};
        }
        pairs.push_back(x);
        pairs.push_back(y);
        woff.push_back(cur.cells);
        cur.cells += cells;
        if (len[x] > cur.maxn) cur.maxn = len[x];
        np++;
        cur.e = np;
      }
    if (cur.e > cur.b) batches.push_back(cur);
  }
  if (batches.empty()) return true;
  long long mxCells = 1;
  for (auto& b : batches)
    if (b.cells > mxCells) mxCells = b.cells;
  bool ok = true;
  const double tc0 = wall_s();
  double tc1 = tc0, tc2 = tc0;
  int *dPairs = nullptr, *dLen = nullptr, *dRpOff = nullptr, *dRp = nullptr, *dCol = nullptr;
  int *dRpOffT = nullptr, *dRpT = nullptr, *dColT = nullptr, *dSoff = nullptr;
  float *dValT = nullptr, *dMass = nullptr, *dMres = nullptr;
  long long* dWoff = nullptr;
  float *dVal = nullptr, *dW = nullptr, *dWeights = nullptr, *dNval = nullptr;
  const size_t np = woff.size();
  CK(cudaMalloc(&dPairs, np * 8));
  CK(cudaMalloc(&dWoff, np * 8));
  CK(cudaMalloc(&dLen, (size_t)N * 4));
  CK(cudaMalloc(&dRpOff, (size_t)N * N * 4));
  CK(cudaMalloc(&dRp, nrp * 4));
  CK(cudaMalloc(&dCol, (nnzTotal + 1) * 4));
  CK(cudaMalloc(&dVal, (nnzTotal + 1) * 4));
  CK(cudaMalloc(&dWeights, (size_t)N * 4));
  CK(cudaMalloc(&dRpOffT, (size_t)N * N * 4));
  CK(cudaMalloc(&dRpT, (nrpT + 1) * 4));
  CK(cudaMalloc(&dColT, (nnzUpper + 1) * 4));
  CK(cudaMalloc(&dValT, (nnzUpper + 1) * 4));
  CK(cudaMemcpy(dRpOffT, rpOffT, (size_t)N * N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRpT, rpT, nrpT * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dColT, colT, nnzUpper * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dValT, valT, nnzUpper * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dNval, (nnzUpper + 1) * 4));
  if (mass) {
    CK(cudaMalloc(&dMass, (nrp + 1) * 4));
    CK(cudaMalloc(&dMres, (nRes + 1) * 4));
    CK(cudaMalloc(&dSoff, (size_t)N * 4));
    CK(cudaMemcpy(dMass, mass, nrp * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dMres, Mres, nRes * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSoff, soff, (size_t)N * 4, cudaMemcpyHostToDevice));
  }
  CK(cudaMalloc(&dW, (size_t)mxCells * 4));
  CK(cudaMemcpy(dPairs, pairs.data(), np * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWoff, woff.data(), np * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dLen, len, (size_t)N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRpOff, rpOff, (size_t)N * N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRp, rp, nrp * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dCol, col, nnzTotal * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVal, val, nnzTotal * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWeights, w, (size_t)N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dNval, 0, (nnzUpper + 1) * 4));
  CK(cudaDeviceSynchronize());
  tc1 = wall_s();
  for (auto& b : batches) {
    int B = (b.maxn + 31) / 32 * 32;
    if (B > 512) B = 512;
    if (B < 32) B = 32;
    for (;;) {
      cons_kernel<<<(unsigned)(b.e - b.b), B>>>(dPairs + 2 * b.b, dWoff + b.b, N, dLen, dRpOffT, dRpT, dColT, dValT, dRpOff, dRp, dCol, dVal,
                                                 dWeights, dW, dNval, inv, dMass, dMres, dSoff, cnorm);
      cudaError_t le = cudaGetLastError();
      if (le == cudaSuccess) break;
      if (B > 32) {
        B /= 2;
        continue;
      }
      CK(le);
    }
    CK(cudaDeviceSynchronize());
    if (verbose) fprintf(stderr, "[gpu] consistency batch %zu pairs, block %d\n", b.e - b.b, B);
  }
  tc2 = wall_s();
  CK(cudaMemcpy(nval, dNval, nnzUpper * 4, cudaMemcpyDeviceToHost));
  if (verbose)
    fprintf(stderr, "[gpu] consistency: alloc+upload %.3f s, kernel %.3f s, download %.3f s\n", tc1 - tc0, tc2 - tc1,
            wall_s() - tc2);
done:
  cudaFree(dPairs);
  cudaFree(dWoff);
  cudaFree(dLen);
  cudaFree(dRpOff);
  cudaFree(dRp);
  cudaFree(dCol);
  cudaFree(dVal);
  cudaFree(dWeights);
  cudaFree(dNval);
  cudaFree(dW);
  cudaFree(dRpOffT);
  cudaFree(dRpT);
  cudaFree(dColT);
  cudaFree(dValT);
  cudaFree(dMass);
  cudaFree(dMres);
  cudaFree(dSoff);
  return ok;
}
