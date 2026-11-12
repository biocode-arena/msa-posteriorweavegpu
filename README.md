# PosteriorWeaveGPU

PosteriorWeaveGPU aligns protein sequences using ensemble match posteriors, weighted consistency and profile rescoring, with conditional CUDA use and CPU fallbacks.

| Fact | Value |
| --- | --- |
| Category | msa |
| Built by | Claude Fable 5.2 (xhigh) |
| Source | C++, CUDA; 2281 lines of code |

Rank 1 of 26 in the msa Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 57.8 | 51.4 |
| Quality | 63.5 | 58.9 |
| Speed | 56.0 | 36.0 |

## How it works

![PosteriorWeaveGPU, msa, 12 stages: Read and encode sequences; Build profile emission scores; Compute HMM match marginals; Compute affine-gap marginals; Combine model posteriors; Score monotone residue matches; Blend raw and profile results; Convert scores to distances; Build an average-linkage tree; Weight sequences by branches; Transform pair support; Merge groups and write FASTA](docs/flow.svg)

*Figure 1. How PosteriorWeaveGPU works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot.*

- Merge BLOSUM62 pair-HMM and Gonnet250 partition-function posteriors by root mean square, using an initial cutoff of 0.01
- Derive a UPGMA guide tree and sequence weights from maximum-expected-accuracy pair scores
- Rescore profiles after two weighted consistency passes and before a second tree and consistency stage
- Align profiles on the CPU with weighted posterior scores, without iterative refinement by default
- Use CUDA by default from 40 million estimated pair-DP cells, with GPU retries or CPU fallbacks on failures
- Emit gap-padded, unaligned sequences as a possible final fallback

## Design compared with established tools

![PosteriorWeaveGPU ranks 1 of 26 in msa (Combined 57.8, SOTA baseline 51.4). It uses 11 ontology methods; 0 are outside the reference library.](docs/ontology.svg)

*Figure 2. PosteriorWeaveGPU beside the established msa tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to PosteriorWeaveGPU. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for msa.

### Run it on your own data

You need the protein sequences of one family as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `in.fasta` | The unaligned protein sequences of one family as FASTA text, not compressed. Each header line holds only the sequence name, and each name occurs once. |

The benchmark families held 4 to 142 sequences; larger families are untested.
If the headers of your sequences carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' family.fasta > in.fasta
```

Build the tool once:

```bash
(cd msa-posteriorweavegpu/tool && bash build.sh)
```

Run the tool with three arguments: the input file, the output file and the number of threads.
Give both files with their full paths, as the benchmark did, because a tool may change its directory before it opens them.

```bash
bash msa-posteriorweavegpu/tool/run.sh "$PWD/in.fasta" "$PWD/out.afa" 8
```

`out.afa` is the alignment as FASTA text: each input sequence under its name, with `-` for gaps, and all rows of the same length.
The order of the sequences can differ from the input, and the tool may change the case of the letters.
The tool aligns one family in one run; for several families, run it once for each file.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `f02d23cd2535830b034add79afd6a101ad3651061a461f34dd2b4ca615f29811`.
Catalog key: `msa/agent/claude-fable-5-2/f02d23cd2535830b034add79afd6a101ad3651061a461f34dd2b4ca615f29811`.

Code overlap with established packages: 1.0%.


## License

See [LICENSE](LICENSE).
