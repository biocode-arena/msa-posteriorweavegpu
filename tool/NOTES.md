# PosteriorWeaveGPU 0.1.0

Consistency-based protein multiple sequence aligner. Posterior match
probabilities of every sequence pair are computed by forward-backward
dynamic programming on the GPU (CUDA), refined by a consistency
transformation (also CUDA), re-estimated once with family profiles, and
turned into a multiple alignment by maximum-expected-accuracy progressive
alignment. Everything also runs on the CPU (same code for the DP cells), which
is used for small families and as a fallback when no GPU is usable.

Entry point: `run.sh <in.fasta> <out.afa> <threads>`; `build.sh` compiles
`src/` into `bin/pweave`.

## Algorithm

1. **Pairwise posteriors (GPU).** For every pair (x, y) two models are
   evaluated with the forward-backward algorithm in log space:
   - a pair HMM with a match state and two pairs of insert states (short and
     long gaps), BLOSUM62 log-odds emissions. The structure follows the
     ProbCons pair HMM, and the seven initial / transition probabilities
     (`h_*` in `src/main.cpp`) are the published ProbCons default values used
     as numerical constants; the emissions are plain BLOSUM62 log-odds, not
     ProbCons' trained tables. All code was written for this tool.
     The extension probability of the long-gap state is raised to 0.97 while
     one sequence is still before its first / after its last residue
     (terminal overhangs), which is what makes large N/C-terminal extensions
     cheap without loosening internal gaps.
   - a partition function over global affine-gap alignments (one insert state
     pair, Gonnet PAM250 scores scaled by 0.87·ln10/10, gap open 4.4 nats,
     extension 0.2 nats, terminal extension 0.05 nats), in the spirit of
     ProbAlign / MSAProbs.
   The two match-posterior matrices are combined cell by cell as the root
   mean square (as MSAProbs does) and cells >= 0.01 are kept as a sparse
   matrix. The same sweep also computes the maximum-expected-accuracy (MEA)
   score of the pair, used as similarity for the guide tree.
2. **Guide tree and sequence weights.** UPGMA on d = 1 - MEA/min(len).
   ClustalW-style branch-sharing weights are read off the tree (normalised to
   mean 1). The weights enter the consistency sums, the profiles and the
   profile-profile scores; without them dense subfamilies swamp orphans
   (ablation below).
3. **Consistency transformation (GPU), 2 passes.**
   P'xy(i,j) = [ (wx+wy) Pxy(i,j) + sum_z wz sum_k Pxz(i,k) Pzy(k,j) ] / sum w,
   restricted to the sparsity pattern of Pxy. Two details differ from the
   textbook version:
   - factors Pxz, Pzy below 0.03 (relative to the current scale) are skipped
     in the sums - no measurable accuracy change in the development checks,
     and about 3x less consistency time on the 142-sequence timing family;
   - the pruning cutoff follows the global shrinkage of the posterior mass
     (`cscale=1`). With many third sequences the sums are diluted, all values
     shrink together, and an absolute 0.01 cutoff then deletes the true
     matches of remote pairs (seen as a collapse on a 110-sequence synthetic
     family; see measurements). Scaling the cutoff with the measured mass
     ratio keeps the method scale-free, because the later alignment step is
     invariant to a global scale.
4. **Profile pass.** From the transformed posteriors each residue gets an
   amino-acid profile: its own residue (weight 3·w) plus the residues it is
   aligned to in the other sequences (weight w_y · posterior). All pairs are
   then re-run through step 1 with the match emission replaced by the average
   log-odds between the two residue profiles (f_x(i)^T · S · f_y(j), times
   1.2). The new posteriors are combined (root mean square) with the
   first-pass ones, then steps 2-3 are repeated. This is the main addition
   over the ProbCons/MSAProbs recipe; it costs a second round of pair DP.
5. **Progressive alignment (CPU).** Along the guide tree, two groups are
   aligned by a gap-penalty-free DP maximising the weighted sum of transformed
   posteriors between their columns (sum-of-pairs MEA, ProbCons style).
6. **Iterative refinement** (tree-edge and random bipartition realignment) is
   implemented but **off**: it gave no gain in the development checks (random
   bipartitions: lower or equal TC on all five sets; tree-edge refinement:
   higher on one synthetic set, lower on the other four).

Output rows keep the input order, names and residues.

`run.sh` wraps the binary with two safety nets that are not expected to
trigger (they did not in any development run): if the aligner exits with an
error or without output it is retried once with `gpu=0`, and if that fails too
(or the first attempt hit the 50-minute limit) the sequences are written
padded with gaps to equal length, i.e. a valid but unaligned file, so that a
single bad family cannot invalidate a whole collection.

## What runs on the GPU

`src/gpu.cu`, three kernels, CUDA device 0 only (whatever the environment
exposes as device 0; no device selection, no CUDA_VISIBLE_DEVICES changes).

- `pair_kernel` - one thread block per sequence pair. The block sweeps the
  (n+1)x(m+1) DP matrix by anti-diagonals (all cells of a diagonal are
  independent; `__syncthreads()` between diagonals): forward, then backward,
  for each of the two models, with three rolling diagonals per state in
  global memory and the forward match values stored in a compact
  diagonal-major layout so that accesses of neighbouring threads are
  coalesced. During the backward sweep each thread forms the posterior of its
  cell, accumulates the ensemble, and appends cells above the cutoff to a
  per-pair sparse list through an atomic counter (the host sorts the list
  into CSR). A third sweep computes the MEA score. In the profile pass the
  emission is a 20-term dot product of per-residue profile vectors. Pairs are
  batched to fit a memory budget (60 % of free device memory, normally at
  most 6 GB per batch). Pairs whose output list overflows are rerun on the
  GPU with the guaranteed capacity; pairs that do not fit in device memory
  are done on the CPU.
- `compact_kernel` - packs the per-pair result lists (written into
  over-provisioned regions) into one dense array so that only the produced
  entries are copied back to the host.
- `cons_kernel` - consistency transformation. All sparse matrices live in
  one CSR pool on the device; one block per pair (x,y), each thread owns
  whole rows i and accumulates the sum over third sequences into a private
  dense scratch row, then gathers on the pattern of Pxy.

The DP cell functions (`src/dp.h`) are shared by the kernel and the CPU path.
The device uses exact `expf/logf` log-sum-exp; the CPU uses a 1/64-step
interpolated table for log(1+e^-d), so the two paths are not bit-identical.
Measured: identical TC/SP on all 8 dev families; on the 60-sequence `ext60`
timing family 56 of 60 rows identical and 99.98 % of the aligned residue pairs
shared between the GPU and the CPU alignment.

**GPU use is conditional**: CUDA start-up (context creation, first
allocation, teardown) costs about 0.3-0.4 s per process on the development
machine, more than the whole CPU run of a
small family. The GPU is used when the pair-DP work (cells x models x passes)
is at least 4e7 (roughly 14 sequences of 400 residues); below that the 8 CPU
threads are faster. `gpu=1` / `gpu=0` (extra argument to `bin/pweave` or
`PWEAVE_OPTS`) force either path. If CUDA is missing at build time
`build.sh` builds a CPU-only binary; if the device cannot be initialised or a
CUDA call fails at run time the CPU path takes over.

## Measured on the development data (8 families of `dev/mini`)

Scored with the official `score.py` (`evalrun.py` in the work directory).
Machine: 8 threads of a Threadripper PRO 5975WX, RTX PRO 6000 Blackwell.

| run | TC | SP | wall, 8 families |
|---|---|---|---|
| default (auto GPU/CPU) | 0.5363 | 0.7489 | 1.04 s |
| `gpu=1` (GPU forced for every family) | 0.5363 | 0.7489 | 2.64 s |
| `gpu=0` (CPU only) | 0.5363 | 0.7489 | 1.13 s |

Per family (default): BB11001 0.982 / 0.991, BB11002 0.000 / 0.611, BB11003
0.628 / 0.765, BB11004 0.571 / 0.692, BB11005 0.261 / 0.608, BB11006 0.479 /
0.669, BB11007 0.655 / 0.866, BB11008 0.714 / 0.789 (TC / SP). The official
`score_run` call from TASK.md on `dev-output/` reports the same means.

No competing aligner is installed in this environment, so there is **no
measured comparison against MAFFT / MUSCLE / Clustal Omega / FAMSA / Kalign**;
none is claimed.

One family (BB11002) scores TC 0 or 0.35 depending on tiny parameter changes:
one sequence carries two copies of the domain and the reference uses the
second copy. Because that single flip moves the 8-family mean TC by 0.044, the
ablations below also report "TC7" (mean TC without BB11002).

### Ablations

Besides `dev/mini`, four synthetic stress sets were derived from the dev
inputs (scripts `mksynth.py`, `mksub.py`, `mksub2.py` in the work directory;
references are the dev references, which the scorer accepts as a subset):
`ext` = random 60-400 residue terminal extensions on ~75 % of the sequences,
`ins` = 40-250 residue internal insertions at non-core positions, `sub` = a
third of the members expanded into 8-16 mutated copies (dense subfamilies +
orphans), `sub2` = every member expanded into 4-9 mutated copies (25-110
sequences). They are proxies, not real families.

TC7 / SP per set; each row changes one option of the default configuration
(`sweep.py`, final build). Per-set means over 7 (TC7) or 8 (SP) families:

| variant | dev | ext | ins | sub | sub2 |
|---|---|---|---|---|---|
| **default** | .613 / .749 | .594 / .730 | .573 / .715 | .581 / .729 | .493 / .693 |
| pair HMM only (`K=1`, no partition-function model) | .579 / .708 | .574 / .704 | .462 / .647 | .571 / .713 | .495 / .650 |
| no profile pass (`profpass=0`) | .607 / .748 | .580 / .715 | .561 / .708 | .587 / .732 | .495 / .685 |
| no sequence weights (`weighted=0`) | .616 / .749 | .589 / .725 | .567 / .726 | .420 / .631 | .509 / .701 |
| 1 consistency pass (`reps=1`) | .610 / .748 | .588 / .723 | .547 / .716 | .584 / .722 | .440 / .666 |
| 3 consistency passes (`reps=3`) | .619 / .751 | .582 / .721 | .583 / .714 | .592 / .735 | .485 / .670 |
| + 100 random refinements (`refine=100`) | .596 / .745 | .594 / .728 | .546 / .704 | .581 / .728 | .493 / .693 |
| + tree-edge refinement (`treeref=1`) | .563 / .737 | .592 / .726 | .553 / .715 | .567 / .721 | .522 / .697 |
| absolute consistency cutoff (`cscale=0`) | .621 / .751 | .593 / .723 | .578 / .716 | .580 / .722 | .475 / .614 |
| no terminal-gap handling (`h_eterm=-1 p_geterm=-1`) | .596 / .741 | .532 / .660 | .552 / .718 | .576 / .727 | .478 / .665 |
| no factor threshold (`ctau=0`) | .622 / .753 | .597 / .729 | .572 / .715 | .583 / .733 | .472 / .677 |

A sixth set made at the end (`ext2`: every sequence gets a 60-400 residue
N-terminal flank, half of them also a C-terminal one, so both sequences of
most pairs overhang at the same end) scores TC 0.539 / SP 0.709 with the
default and TC 0.367 / SP 0.608 without the terminal-gap handling (8-family
means including BB11002).

Reading: the second model, the sequence weights (on unbalanced families) and
the terminal-gap handling (on extended sequences) are the large effects. The
profile pass is a small gain on dev/ext/ins (about +0.01 TC7) and neutral to
slightly negative on the two subfamily proxies; it doubles the pair-DP time.
The scale-following cutoff is neutral except on the 25-110 sequence proxy,
where it prevents the collapse (SP .614 -> .693). Refinement never helped.
Other things tried and dropped because they did not help: a third/fourth
ensemble model, unequal ensemble weights (0.25-0.65 for the pair HMM), other
matrix assignments (BLOSUM45/80, PAM250), a
length-difference-adaptive long-gap extension, an "alignedness" match bonus in
the profile pass, a second profile pass, richer profiles (aligned residues
weighted up to undo the consistency shrinkage), evidence-weighted normalisation of
the consistency sums (helped `sub2`, hurt `ins`).

### Speed

Wall time and peak RSS of `run.sh` at 8 threads (`/usr/bin/time`), single
runs. The `big*` / `long*` families are synthetic (mutated copies), used only
for timing; "CPU only" is the same binary with `gpu=0`.

| input | sequences x length | GPU path | CPU only | peak RSS (GPU path) |
|---|---|---|---|---|
| dev/mini, all 8 families | 4-14 x 80-520 | 1.04 s total (7 of 8 families stay on the CPU) | 1.13 s total | < 0.1 GB |
| dev/mini, GPU forced | | 2.64 s total (~0.3-0.4 s CUDA start-up per family) | | |
| big30 | 30 x ~400 | 0.53 s | | 0.30 GB |
| big60 | 60 x ~400 | 1.25 s | 12.6 s | 0.69 GB |
| big142 | 142 x ~400 | 6.97 s | 115 s (earlier build) | 3.1 GB |
| sub2/BB11005 | 110 x ~400 | 3.59 s | | 1.8 GB |
| ext60 | 60 x 500-1700 | 1.57 s | 47 s | 0.64 GB |
| long40 | 40 x ~2500 | 3.86 s | 161 s (earlier build) | 0.75 GB |
| xlong12 | 12 x ~6000 | 6.56 s | | 0.61 GB |
| many300 | 300 x ~150 | 4.61 s | | 2.2 GB |

Stage times from `verbose=1` (final build):

- big60: pair stage 7.25 s on 8 CPU threads vs 0.63 s with the GPU (which
  includes ~0.35 s of CUDA start-up / first allocation and the host-side
  sparse-matrix building); guide tree + four consistency passes 5.2 s vs
  0.52 s; progressive alignment 0.08 s on both.
- big142 (GPU): pair stage 1.5 s. Its two kernel runs take 0.17 s and 0.29 s
  (10,011 pairs, 1.6e9 DP cells x 2 models, forward + backward + MEA; the
  second run uses profile emissions); compaction, download and unpacking of
  the sparse results take another 0.2-0.25 s per run. The four consistency
  passes take 4.9 s: kernel 0.64-0.88 s each, host-side packing 0.12 s,
  upload/download ~0.17 s each. Progressive alignment 0.2-0.4 s. The
  consistency kernel (random access into the CSR pool) is the largest single
  cost for the largest families.
- End to end the GPU path is 10x (big60), 30x (ext60), and with an earlier
  build of the CPU path 16x (big142) and 42x (long40) faster than CPU only.
- xlong12 is the weak spot of the block-per-pair design: only 66 blocks are
  active, so the device is far from saturated (pair stage ~3 s).

The GPU only pays off above the work threshold; forcing it on the dev set
triples the total time because of context creation.

## Limits and honest caveats

- Development data are 8 small, very divergent families; every tuning
  decision rests on them and on synthetic derivatives. Differences below
  about 0.01-0.02 TC are not resolvable with this data, and the hidden
  families with many sequences / long extensions were only approximated.
- Runtime and memory grow with N^2·L^2 (pair DP, GPU) and N^3·L·k^2
  (consistency). 142 sequences of ~400 residues take about 7 s on the GPU and
  3.1 GB of host RAM; without a GPU the same input takes about two minutes. The
  tool is in the "accurate but slow" class: it will be much slower than
  FAMSA/Kalign and it has a ~0.3 s floor whenever the GPU is used.
- Repeats / domain duplications are not modelled (global pair models).
- Sequences of length 0 are emitted as all-gap rows. Residues outside the 20
  standard letters are scored as X (B/Z as the NCBI matrices define them).
- GPU and CPU paths are not bit-identical (see above).

## Compliance

No alignment program or library is called, linked or vendored, and no source
code of one was read or copied during development; the method is an
independent implementation of published ideas (listed below) plus the
additions described above. numpy/scipy are not used by the tool at all
(Python only drives the development scoring scripts). The development
references were used for scoring only; nothing derived from them is embedded
except the choice of the handful of numeric options documented above.

## References (ideas; no code was copied)

- Do, Mahabhashyam, Brudno, Batzoglou. ProbCons: probabilistic
  consistency-based multiple sequence alignment. Genome Res 2005 (pair-HMM
  posteriors, consistency transformation, MEA progressive alignment).
- Liu, Schmidt, Maskell. MSAProbs. Bioinformatics 2010 (root-mean-square
  combination of pair-HMM and partition-function posteriors, weighted
  consistency).
- Roshan, Livesay. Probalign. Bioinformatics 2006 (partition-function
  posteriors).
- Gudys, Deorowicz. QuickProbs. PLoS ONE 2014 (GPU posterior / consistency
  computation as a design precedent).
- Thompson, Higgins, Gibson. CLUSTAL W. NAR 1994 (tree-based sequence
  weights).
- Substitution matrices: BLOSUM62 and the Gonnet PAM250 matrix as distributed
  by NCBI (ftp.ncbi.nih.gov/blast/matrices), converted to `src/matrices.h`.

## Commands run during development

All from the `work/` directory; helper scripts (`evalrun.py`, `sweep.py`,
`mksynth.py`, `mksub.py`, `mksub2.py`, `one.py`, `diag.py`) live there, outside
the tool directory.

```sh
# build and run
align/build.sh
align/run.sh ../dev/mini/BB11001/in.fasta dev-output/BB11001/out.afa 8

# self-scoring of the 8 dev families (wrapper around ../score.py; runs align/bin/pweave)
python evalrun.py dev-output            # default
python evalrun.py dev-output-gpu gpu=1  # GPU forced
python evalrun.py dev-output-cpu gpu=0  # CPU only
# and the official snippet from TASK.md (score_run on dev-output/)

# synthetic stress sets, option sweeps (one line of TC/TC7/SP per option set)
python mksynth.py; python mksub.py; python mksub2.py
python sweep.py "" "K=1" "profpass=0" "weighted=0" "reps=1" "reps=3" "refine=100" \
                "treeref=1" "cscale=0" "h_eterm=-1 p_geterm=-1" "ctau=0"

# timing / memory
/usr/bin/time -f "%e s %M KB" align/run.sh synth/big/big142/in.fasta /tmp/x.afa 8
align/bin/pweave synth/big/big142/in.fasta /tmp/x.afa 8 verbose=1          # stage times
align/bin/pweave synth/big/big60/in.fasta /tmp/x.afa 8 gpu=0 verbose=1    # CPU-only path

# robustness
cp -r align /tmp/fresh_align && rm -rf /tmp/fresh_align/bin
(cd /tmp/fresh_align && env -u LD_LIBRARY_PATH ./build.sh)                 # fresh-copy build
CUDA_VISIBLE_DEVICES="" align/bin/pweave synth/big/big30/in.fasta /tmp/x.afa 8   # no-GPU fallback test only
g++ -O3 -std=c++17 -pthread -DNO_CUDA align/src/main.cpp -o scratch/pweave_cpu   # CPU-only build
align/bin/pweave synth/big/big30/in.fasta /tmp/x.afa 8 gpu=1 ocap=1       # output-overflow path
# final regression: all 48 dev + synthetic families through run.sh, output validity checked
```

The final regression (48 families: dev, the four proxy sets, eight timing
families up to 142 x ~1300 residues and 300 x 150) ran in 50 s in total with no
failure and no fallback; the slowest family took 9.4 s.
