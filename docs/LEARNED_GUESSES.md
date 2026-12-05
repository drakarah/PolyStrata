# Learned expert guesses (`STRATA_POLY_GUESS_LEARN=1`)

Opt-in, off by default. `strata-poly` only, CUDA and HIP builds (not Metal).

## What it is for

While an answer is written, an expert that is not in VRAM runs on the CPU. To move some of them to the card, the
engine already guesses the next layer's experts and uploads up to four a token from the pinned copy in RAM while the
CPU computes this layer's (`vram_ahead()`). The guess is the next layer's router applied to this layer's input.

`STRATA_POLY_GUESS_LEARN=1` replaces that guess with one that learns while the engine runs:

- **Two layers ahead.** The router of the layer two MoE layers ahead is applied to this layer's input (in the same
  launch as before), and the uploads go out at the next layer, a whole layer before they are needed.
- **A correction learned online.** The router's input is projected to 64 values by a fixed random matrix, and a
  matrix per layer turns those into a correction of the 256 scores. Once the guessed layer's own router has run, its
  scores are the answer the guess should have given, and the matrix takes a normalized least-mean-squares step
  toward them. Nothing is trained beforehand and nothing is saved: it starts as the plain router guess and learns
  from the first token.
- **By probability, not by count.** The guesses whose probability (a softmax over the layer's experts) passes 0.01
  are uploaded, likeliest first, at most two a call, in place of a fixed number a token. The learned scores are
  well calibrated: of the guesses at 0.02 or more, 98% were right.
- **Off the router's way.** The correction and the learning step run on a stream of their own while the CPU computes
  the layer's experts, and the uploads on a low-priority stream in an expert's three matrices, so the call's own
  upload of its likeliest miss goes between them.

The routers' scores, the tokens and the arithmetic of every expert are the same; what changes is where some experts
are computed. An expert computed on the card and on the CPU differs in its last digits, as with the uploads without
it, so a greedy answer can differ from a run without it in the same way two runs with expert swaps can.

It is on only where the uploads ahead are: not with `--expert-swaps 0`, `--batch`, `STRATA_POLY_AHEAD=0` or the
card-far copies, not when the staging buffer has room for fewer than four experts (Inkling 2 Mini's 5 MB experts on
an 8 GB card), and not when only part of the experts outside VRAM are held in RAM (`--ram-experts-mib`).

## Measured

Qwen4-35B-A3B UD-IQ4_XS (Unsloth), RTX 4060 Laptop 8 GB, i9-12900H (14 CPU threads), Linux, CUDA 13.4, `--kv q8_0`,
300-token answers to a short coding request, drafting on (the default).

**How good the guesses are.** The routing of 7 answers (7 languages and tasks, about 500 tokens each, without
drafting) was recorded with the experts in VRAM at every step, and replayed offline, learning from nothing on the
three test answers. The share of the experts the CPU had to compute that the guesses would have sent in time:

| Guesses two MoE layers ahead | one upload a layer | half an upload a layer on average |
| --- | ---: | ---: |
| next router, the same number a layer | 18.9% | 8.6% |
| next router, by probability | 22.5% | 14.8% |
| learned correction (64 values), the same number a layer | 28.3% | 13.3% |
| **learned correction (64 values), by probability (the setting)** | **35.1%** | **24.0%** |
| learned correction on the whole input (2,048 values), by probability | 39.5% | 27.2% |
| for comparison: the next router one layer ahead, the same number (as without the setting) | 26.4% | 13.9% |

The engine sent about half an upload a layer on average in these runs.

**In the engine**, with an earlier version of the same code (the projection to 256 values, the correction on the
router's stream), the CPU's work per layer call logged, two runs each: the distinct experts the CPU computed fell
from 21,644 to 19,005 (-12%), the calls with none rose from 13% to 18%, and the CPU's time from 1,233 to 1,162 ms
(-6%); each expert left took about 5% longer, since the uploads read the same RAM. On the upload stream the calls'
own uploads that waited more than 0.1 ms went from 9% to 5%.

**Speed: not faster on this laptop.** Default settings, the build without it against the one with it, 6 rounds,
alternating which ran first: 76.85 ± 5.70 against 73.81 ± 6.43 tokens/s, the setting faster in 1 round of 6. The
expert uses from VRAM went from 78.7% to 80.8% and the CPU's experts from 4.00 to 3.88 ms a token, but the wait for
the router grew from 5.07 to 5.32 ms. With the guesses there the uploads read the RAM the CPU's experts read, and the
experts the CPU no longer computes are worth about 0.25 ms a token here: within the spread of these runs.

## Where it may help

The CPU's share of a token's time is what it can shorten. On the laptop above an expert on the CPU costs about
45 µs, and the experts the CPU computes are about 4 ms of a 13 ms token. A slower CPU or slower RAM, a smaller card
that keeps fewer experts, a larger model, or a faster bus (more uploads in the same time) give it more to take.
Reports from such machines are asked for in [TEST_REQUESTS.md](TEST_REQUESTS.md).

## Settings

| Variable | Default | |
| --- | ---: | --- |
| `STRATA_POLY_GUESS_LEARN` | off | `1`: on |
| `STRATA_POLY_GUESS_DIST` | 2 | MoE layers ahead the guesses are made (2 at least) |
| `STRATA_POLY_GUESS_RANK` | 64 | the projection's size (256: a little more right, 4 times the memory traffic) |
| `STRATA_POLY_GUESS_MU` | 0.6 | the learning rate (0.3 to 1.0 measured, 0.6 best) |
| `STRATA_POLY_GUESS_THR` | 0.01 | the probability a guess needs to be uploaded |
| `STRATA_POLY_GUESS_CAP` | 2 | uploads a call at most |

Memory for Qwen4-35B-A3B (41 layers, 256 experts) at the default size: about 10 MiB of VRAM (the projection
0.5 MiB, the corrections 2.6 MiB, the last guesses' inputs and scores 6.4 MiB) and 5.1 MiB of pinned RAM for the
scores.

## Tried and left out

- **The full 2048-value input in place of the projection:** a little more right (27.2% against 25.7% and 24.0% for
  256 and 64 values, two layers ahead), but its matrices did not stay in the card's cache and cost about 1 ms a token.
- **The correction on the router's own stream:** the host waits for that stream, and it added 0.4 to 0.8 ms a token.
- **The guesses on the same upload stream as the calls' own misses:** a miss the card waited for queued behind them
  (21% waited more than 0.1 ms, against 9% without guesses).
- **Reading the CPU's likeliest experts into its caches while it waits for the router:** 27% of the experts the CPU
  then computed had been read, but from the cache they were at most 10% faster on this CPU, and decode was slower.
- **A chain over expert numbers** (which experts follow which, counted online): 43% of the next layer's 8 experts
  in 8 guesses, against 62% for the next router and 74% for the learned correction on the whole input.
- **The previous token's experts:** better than the router in a few layers, worse overall (48%).
