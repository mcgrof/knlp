# fdec: fight decode

fdec is the knlp method for combining decode optimizations and showing that
the combination is safe. A decode step on a GPU is limited by the bytes it
moves, not by arithmetic, and those bytes sit in separate pools: the model
weights, the KV cache and the output head. Each pool has its own best
reducer. No single technique wins decode, so the useful result is a set of
reducers that work together, with a measurement that shows they do not
damage each other.

We call each reducer a *brick*. A brick attacks one byte pool and has a
solo result of its own. fdec adds one rule on top: a brick counts only
after it has been measured together with every other brick, on text that no
calibration step has seen. `make defconfig-fdec && make` runs that
measurement and fails if any combination does not compose.

Measured on Qwen2.5-7B, Llama-3.2-3B and Qwen3-8B, the three dense-model
bricks compose in all eight combinations. The full stack removes
40% to 46% of the bytes a decode step reads at a 32,768-token context,
at a perplexity cost of 0.14% to 0.26%; the 95% intervals of the cost
end below 0.5%. On GSM8K and MMLU
the full stack answers as many questions as the 16-bit model within the
resolution of the test: the 95% interval of the
[difference in accuracy](#task-accuracy) contains zero for all three
models on both tasks. A fourth brick, the trained cartridge, is measured
on one model: with int8 weights and the asymmetric KV cache together it
costs 0.1% in loss, and the two costs add within the resolution of the
test. It is a candidate and is not in the matrix yet. A second candidate
for the same pool, a [selected store](#a-store-read-with-the-bricks) of the
record's own cache, composes with the full stack on Qwen3-8B and
Llama-3.1-8B-Instruct: the bricks cost no more through the store than on
the whole record, and every 95% interval of that difference contains zero.

## Contents

- [Why decode needs several bricks](#why-decode-needs-several-bricks)
- [The bricks](#the-bricks)
- [What "composes" means](#what-composes-means)
- [The measured matrix](#the-measured-matrix)
- [Task accuracy](#task-accuracy)
- [Cartridges as a brick](#cartridges-as-a-brick)
- [What the measurements corrected](#what-the-measurements-corrected)
- [Speed so far](#speed-so-far)
- [Running it](#running-it)
- [Adding a brick](#adding-a-brick)
- [Limits and open cells](#limits-and-open-cells)

## Why decode needs several bricks

Autoregressive decode at low batch is memory-bound. For each generated token
the GPU reads every weight in the decoder blocks once, reads the whole KV
cache, and multiplies the hidden state against the output head. The
arithmetic is small next to the memory traffic, so latency follows bytes
read divided by memory bandwidth. This is the result of the
[memory-traffic saturation study](memory_traffic_saturation_in_autoregressive_decode.md).

The pools do not have fixed shares. For Qwen2.5-7B at a 32,768-token
context the decoder blocks are about 81% of the bytes, the KV cache 12%
and the output head 7%. The KV bytes grow linearly with context and with
batch, and the head bytes grow with vocabulary size. A reducer for one
pool therefore has a ceiling set by that pool's share, and the stack needs
one reducer per pool.

Two kinds of optimization exist. *Byte movement* bricks reduce what a step
reads: quantized weights, a quantized or shorter KV cache, a partial read of
the head. *Arithmetic intensity* bricks do more useful work per byte read,
for example by moving a mixed-precision attention kernel onto Tensor Cores.
The matrix on this page measures the byte movement bricks.
[Speed](#speed-so-far) is a separate measurement.

## The bricks

| brick | pool | what it does | solo result |
|---|---|---|---|
| int8 weights | decoder blocks | group-wise int8 for every linear layer, no calibration | 49% fewer block bytes, near-lossless ([weight quantization study](fim_quantization.html)) |
| asymmetric KV cache | KV cache | keys stay 16-bit, values go to FP8 by a direct cast | 25% fewer KV bytes ([asymmetric quantization](asymmetric-quantization.html)) |
| certified LM-head decode | output head | int8 screen of the head, exact fetch of the rows that can still win | exact argmax from 51% to 56% of the head ([certified decode](lm-head-decode.md)) |
| trained cartridge | KV cache length | a trained KV prefix replaces a long document | a few hundred cache positions in place of the document ([cartridges](cartridges.html)) |
| selected store | KV cache length | selected cells of the record's own cache, coded at 8-bit keys and 4-bit values, with no training | a file of 2% to 5% of the 16-bit cache of the document ([cartridges against stores](cartridges-vs-stores.html)) |

The weight brick is int8 and not int4. The Fisher-sensitivity study that
ranked which weights need more bits found int8 to be the point where quality
holds without calibration. Int4 looked good on a six-prompt proxy. On a
held-out evaluation it costs 5% to 19% in perplexity, with or without
activation-aware scaling or second-order error compensation, so it is not in
the stack.

The KV brick keeps keys at 16 bits because keys are what break. Symmetric
FP8 keys collapse on models with large key bias, and the damage follows the
bias magnitude ([FP8 failure atlas](fp8-kv-failure-atlas.html)).

### The evidence behind each choice

Each choice rests on a measurement that has its own page. The table gives
the result that decided the choice and the page that holds it.

| choice | result that decided it | results page |
|---|---|---|
| Weights at int8 and not int4 | int8 agrees with the 16-bit model on 0.98 of the predicted tokens, with perplexity unchanged. Int4 costs 5% to 19% in perplexity on held-out text, with or without activation-aware scaling (AWQ) or second-order error compensation (GPTQ). | [weight quantization study](fim_quantization.html) |
| Keys stay at 16 bits | With FP8 keys, Qwen2.5-7B solves 5 of 1,319 GSM8K problems. The damage follows the size of the key bias. | [TurboQuant comparison](turboquant-comparison.html), [FP8 failure atlas](fp8-kv-failure-atlas.html) |
| Values at FP8 | K16/V8 saves 25% of the KV bytes. Its prediction loss changes by 0.0008 nats per token or less on four models at an 8,192-token context, and the largest increase is 0.0003. | [KV compression frontier](kv-compression-frontier.html), [asymmetric quantization](asymmetric-quantization.html) |
| K16/V8 and not a smaller format | TurboQuant at 4 bits saves 63% to 66% of the cache. In the Qwen3-8B serving test at the 8K pressure load it met the latency targets for 14 of 1,870 requests, and K16/V8 met them for all 1,870. A predictor of the values at the bytes of K16/V8 added 0.067 to 0.168 nats per token. | [TurboQuant comparison](turboquant-comparison.html), [K16/V8 against a LowRAM-style predictor](asymmetric-lowram.html) |
| No FP8 keys with a stored bias | The repair recovers the quality, but its serving path has 0.654 times the request throughput at equal memory. | [pre-bias repair study](bias-aware-kv-quantization.html) |
| K16/V8 in a serving engine | With packed int4 weights, at 8,192 input tokens and batch 32 on one H100, it gives 3.45% more request throughput than a 16-bit cache with the same KV bytes. | [asymmetric KV results](asymmetric-results.html#throughput) |
| An exact output head | The certificate returns the float32 argmax at every position. On held-out hidden states it reads 51% to 56% of the head. | [certified decode](lm-head-decode.md) |
| KV cache length: two candidates | A selected store builds in under 80 seconds per record. From half of the cartridge's bytes it answers as well as a trained cartridge, or better, on three readers. On two readers, int8 weights and the K16/V8 cache cost no more through a store than on the whole record. Neither is in the matrix. | [the store with the bricks](#a-store-read-with-the-bricks), [cartridges against stores](cartridges-vs-stores.html), [cartridges](cartridges.html), [cartridge quantization study](cartridge-asymmetric-quantization.html), [stores on SSD](mflashkv.html) |

Linear-attention models (Gated DeltaNet, Mamba2, RWKV) remove the KV pool
instead of shrinking it. They are a model class and not a brick: the KV and
cartridge bricks do not apply to them, and the weight and head bricks have
not been measured on them.

## What "composes" means

A cell is one model with one subset of bricks enabled. The harness measures
every subset, so three bricks give eight cells. A cell composes when three
conditions hold.

1. It runs. A shape, dtype or code-path conflict is recorded as a failed
   cell, not as a crash.
2. Every exactness claim still holds. The LM-head certificate must return
   the token that the full output head selects, computed in float32, at
   every evaluated position of that cell's own model. It is checked on
   hidden states that the other bricks have already perturbed.
3. Quality costs add and do not multiply. The increase in log-perplexity of
   the cell minus the sum of the increases of its bricks measured alone is
   the interaction term. The upper end of its 95% interval must be at most
   0.01, so an evaluation that is too small to resolve the limit does not
   pass.

Quality is measured against the unmodified 16-bit model on WikiText-2 test:
perplexity, top-1 agreement of the predicted token, and mean KL divergence.
Calibration, where a brick needs it, uses WikiText-2 train. The harness
also reports the bytes each cell reads per token from an analytical model
of the three pools. The input embedding is left out of that model because a
decode step reads one row of it.

## The measured matrix

Each run uses 8,192 evaluation tokens and 65,536 calibration tokens. "Bytes
saved" is the reduction in bytes read per decode step at a 32,768-token
context and batch 1. "Head read" is the fraction of the dense output head
that the certificate reads, with its int8 screen of the head included. The
page calls that screen the shadow.

The three models were measured in bfloat16 on one Radeon Pro W7900 with
PyTorch 2.9.1 and transformers 4.57.1, at knlp commit
[`d675cb036`](https://github.com/mcgrof/knlp/commit/d675cb036), with the
direct FP8 cast of the values.

### Qwen2.5-7B

Baseline perplexity 8.443. Bytes read per token: decoder blocks 13051 MB
(81%), KV cache 1879 MB (12%), output head 1090 MB (7%).

| cell | perplexity | top-1 agreement | KL | certificate exact | head read | bytes saved |
|---|---:|---:|---:|---|---:|---:|
| none | 8.443 | 1.000 | 0.0000 | n/a | n/a | 0.0% |
| int8 weights | 8.449 | 0.976 | 0.0018 | n/a | n/a | 40.1% |
| asymmetric KV | 8.452 | 0.980 | 0.0018 | n/a | n/a | 2.9% |
| certified head | 8.443 | 1.000 | 0.0000 | yes | 55.9% | 3.0% |
| int8 weights + asymmetric KV | 8.465 | 0.973 | 0.0026 | n/a | n/a | 43.0% |
| int8 weights + certified head | 8.449 | 0.976 | 0.0018 | yes | 56.0% | 43.1% |
| asymmetric KV + certified head | 8.452 | 0.980 | 0.0018 | yes | 55.9% | 5.9% |
| all three | 8.465 | 0.973 | 0.0026 | yes | 56.0% | 46.0% |

### Llama-3.2-3B

Baseline perplexity 11.811. Bytes read per token: decoder blocks 5637 MB
(55%), KV cache 3758 MB (37%), output head 788 MB (8%).

| cell | perplexity | top-1 agreement | KL | certificate exact | head read | bytes saved |
|---|---:|---:|---:|---|---:|---:|
| none | 11.811 | 1.000 | 0.0000 | n/a | n/a | 0.0% |
| int8 weights | 11.812 | 0.983 | 0.0013 | n/a | n/a | 27.2% |
| asymmetric KV | 11.822 | 0.981 | 0.0011 | n/a | n/a | 9.2% |
| certified head | 11.811 | 1.000 | 0.0000 | yes | 51.4% | 3.8% |
| int8 weights + asymmetric KV | 11.828 | 0.980 | 0.0018 | n/a | n/a | 36.5% |
| int8 weights + certified head | 11.812 | 0.983 | 0.0013 | yes | 51.4% | 31.0% |
| asymmetric KV + certified head | 11.822 | 0.981 | 0.0011 | yes | 51.4% | 13.0% |
| all three | 11.828 | 0.980 | 0.0018 | yes | 51.4% | 40.2% |

### Qwen3-8B

Baseline perplexity 15.024. Bytes read per token: decoder blocks 13892 MB
(70%), KV cache 4832 MB (24%), output head 1245 MB (6%).

| cell | perplexity | top-1 agreement | KL | certificate exact | head read | bytes saved |
|---|---:|---:|---:|---|---:|---:|
| none | 15.024 | 1.000 | 0.0000 | n/a | n/a | 0.0% |
| int8 weights | 15.048 | 0.980 | 0.0017 | n/a | n/a | 34.2% |
| asymmetric KV | 15.036 | 0.983 | 0.0013 | n/a | n/a | 6.0% |
| certified head | 15.024 | 1.000 | 0.0000 | yes | 54.1% | 2.9% |
| int8 weights + asymmetric KV | 15.059 | 0.978 | 0.0021 | n/a | n/a | 40.3% |
| int8 weights + certified head | 15.048 | 0.980 | 0.0017 | yes | 54.1% | 37.1% |
| asymmetric KV + certified head | 15.036 | 0.983 | 0.0013 | yes | 54.1% | 8.9% |
| all three | 15.059 | 0.978 | 0.0021 | yes | 54.1% | 43.1% |

All 24 cells compose. The certificate is exact in every cell that has it,
including the cells where int8 weights and FP8 values have changed the
hidden states it certifies. A shadow built from the unmodified model reads
the same fraction of the head as one rebuilt for the quantized model, so
the artifact does not need rebuilding when the other bricks change.

Only int8 weights and the asymmetric cache change the logits, so each model
has one interaction term in perplexity: the cost of the two bricks together
minus the sum of their costs alone. The certified head returns the exact
token and changes no logit, so its check is exactness and not perplexity.

| model | interaction term, log-perplexity | 95% interval | cost of the full stack, perplexity | 95% interval |
|---|---:|---|---:|---|
| Qwen2.5-7B | +0.0008 | -0.0008 to +0.0024 | +0.26% | +0.04% to +0.47% |
| Llama-3.2-3B | +0.0004 | -0.0009 to +0.0018 | +0.14% | -0.05% to +0.33% |
| Qwen3-8B | -0.0001 | -0.0023 to +0.0020 | +0.23% | -0.01% to +0.48% |

Each 95% interval takes the 16 evaluation sequences of 512 tokens as the
observations, because the positions of one sequence share a context. The
limit for the interaction term is 0.01.

Every interval of the interaction term contains zero, and its ends are
within 0.0024 of zero, a quarter of the limit. The evaluation therefore
resolves the limit: an interaction of 0.01 would be far outside each
interval. Since commit
[`3fcdc066b`](https://github.com/mcgrof/knlp/commit/3fcdc066b) the rule
compares the upper end of the interval with the limit, and every cell of
this run passes it. The full stack costs 0.14% to 0.26% in perplexity, and
the intervals of that cost end at 0.33% to 0.48%. An earlier run at commit
[`0d5fe72b6`](https://github.com/mcgrof/knlp/commit/0d5fe72b6) on the same
GPU, with the direct cast selected by an option, gives the same perplexity,
top-1 agreement and KL in every cell, in all digits. The fraction of the
head that the certificate reads differs by at most 0.02 points between the
two runs.

Top-1 agreement is the more sensitive measure. int8 weights and the
asymmetric cache each change about 2% of the predicted tokens, and the full
stack changes 2% to 3%, while perplexity moves by at most 0.26%. The changed
predictions are therefore near-ties. The next section checks what that does
to answers.

### The FP8 cast of the values

The asymmetric cache casts each value to FP8 as it is. That is the default
of the vLLM FP8 cache, so the cell computes what a serving engine computes.
The first version of these tables divided each value tensor by one scale
before the cast, which uses the whole FP8 range. With that scale the cells
that contain the cache have a log-perplexity 0.0001 to 0.0012 lower and a
top-1 agreement within 0.001, every cell composes, and the full stack is
within 0.14% of the 16-bit perplexity. The cells without the cache are
identical in the two runs. `--kv-scale tensor` selects this variant. Both
variants were also measured on one RTX 4090 with PyTorch 2.10, for
Qwen2.5-7B and Llama-3.2-3B. Every cell composes there, and the two GPUs
agree within 0.008 in perplexity and 0.004 in top-1 agreement in every cell.
With the direct cast, the full stack on the RTX 4090 is within 0.17% and
0.10% of the 16-bit perplexity of the two models. The interaction term on
that GPU is +0.0003 on Qwen2.5-7B, with a 95% interval from -0.0016 to
+0.0023, and -0.0003 on Llama-3.2-3B, with an interval from -0.0015 to
+0.0008. A second run there also repeats every perplexity, agreement and KL
value.

## Task accuracy

On three models, 26 of 30 paired comparisons show no difference in task
accuracy between a cell with bricks and the 16-bit model: the 95% interval
of the difference contains zero. With all three bricks, MMLU accuracy is
56.77% against 56.57% on Llama-3.2-3B, 74.17% against 74.25% on Qwen2.5-7B
and 75.05% against 74.96% on Qwen3-8B. GSM8K accuracy with all three bricks
is 29.3% against 29.4% on Llama-3.2-3B, 81.0% against 81.1% on Qwen2.5-7B
and 89.4% against 88.9% on Qwen3-8B. The interval of each of these six
differences contains zero.

Four of the 30 intervals exclude zero: two losses and two gains. On
Qwen2.5-7B, int8 weights with the asymmetric cache lose 0.21 points of MMLU
accuracy, and the certified head alone loses 1.29 points of GSM8K accuracy.
On Qwen3-8B, int8 weights alone gain 1.36 points of GSM8K accuracy and the
certified head alone gains 0.83 points. None of the four is significant
after a correction for the 30 comparisons. A test of each table as a whole
finds that the cells of the two GSM8K tables of the Qwen models differ among
themselves: the lowest and the highest cell are 2.35 and 1.82 points apart,
and the 16-bit cell is between them.

Control runs test these differences, each with a rule set before the run.
The six controls are done, and none reproduces its difference. The table
gives the result of each control. Two more runs ask why the two gains of
Qwen3-8B appear on its test problems. The gains belong to the arithmetic of
one run: on a second GPU the same two cells are 0.53 and 0.15 points above
the 16-bit cell, with intervals that contain zero.

| Difference in the task tables | Control | Result of the control | Outcome by the rule |
|---|---|---|---|
| Qwen2.5-7B, MMLU: int8 weights with the asymmetric cache are 0.21 points below the 16-bit model | The same cell with two other int8 group sizes and with another FP8 cast of the values | Mean difference of 0.00 points from the 16-bit model, with a 95% interval from 0.14 points below to 0.14 points above | Not reproduced |
| Qwen2.5-7B, GSM8K: the certified head is 1.29 points below the 16-bit model | The same cell on 3,957 other problems | 0.28 points above, with a 95% interval from 0.16 points below to 0.72 points above | Not reproduced |
| Qwen2.5-7B, GSM8K: three cells span 2.35 points | The same cells on 3,957 other problems | The cells span 0.45 points in the reverse order, and the test finds no difference among them (p 0.29) | Not reproduced |
| Qwen3-8B, GSM8K: int8 weights are 1.36 points above the 16-bit model | The same cell on 2,638 other problems, and with two other int8 group sizes on the test problems | Other problems: 0.23 points below, with a 95% interval from 0.78 points below to 0.33 points above. On the test problems the gain returns with group size 256 (0.91 points above) and not with group size 64 (0.08 points above) | Not reproduced |
| Qwen3-8B, GSM8K: the certified head is 0.83 points above the 16-bit model | The same cell on 2,638 other problems | 0.08 points below, with a 95% interval from 0.50 points below to 0.34 points above | Not reproduced |
| Qwen3-8B, GSM8K: four cells span 1.82 points | The same cells on 2,638 other problems | The cells span 0.57 points in the reverse order, and the test finds no difference among them (p 0.24) | Not reproduced |

The first column gives a difference whose 95% interval excludes zero, or a
table whose cells differ in the test of the table as a whole. The
subsections below give each rule and the data of each control. The other
problems are training problems of GSM8K, which the models may have seen. The
int8 group size is the number of weights that share one scale; the task
tables use 128.

Perplexity and top-1 agreement are measured on running text. The task check
asks what a user asks: does a model with the bricks answer as many questions
correctly as the 16-bit model?
[`scripts/fdec_task_acc.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_task_acc.py)
scores every cell on the same items, so each comparison is paired.

GSM8K is 1,319 grade-school math problems. The prompt holds eight worked
examples, decoding is greedy, and an answer is correct when the first number
after the answer marker equals the reference. A completion with no answer
marker counts as wrong. MMLU is 14,042 four-choice questions with five
examples per subject; the answer is the choice letter with the largest
logit. A certified-head cell computes the logits of the last position in
float32, which is the token the certificate returns. The other cells take
the largest 16-bit logit, so the two can differ where the two largest logits
tie within the 16-bit rounding step. Every table has the certified head
alone and in the full stack. The asymmetric KV cells cast the values to FP8
directly, as the [matrix](#the-fp8-cast-of-the-values) does.

All runs are in bfloat16. Llama-3.2-3B and Qwen2.5-7B ran at knlp commit
[`4aa007a2c`](https://github.com/mcgrof/knlp/commit/4aa007a2c) on one RTX
4090 with PyTorch 2.10 and transformers 5.3.0, in batches of up to 16
prompts for Llama-3.2-3B and 8 for Qwen2.5-7B. Qwen3-8B ran at the same
commit on one Radeon Pro W7900 with PyTorch 2.9.1 and transformers 4.57.1,
in batches of 32 prompts for GSM8K and up to 16 for MMLU. An earlier GSM8K
run of Qwen2.5-7B serves as a control below. It ran on the W7900 at
[`dd3a68306`](https://github.com/mcgrof/knlp/commit/dd3a68306), with the
certified-head cell at
[`0d5fe72b6`](https://github.com/mcgrof/knlp/commit/0d5fe72b6), in batches
of 32 prompts and with one FP8 scale per value tensor.

The 16-bit references are close to the published scores of the models. The
MMLU accuracy of Llama-3.2-3B averaged over the 57 subjects is 57.95%, and
its [model card](https://huggingface.co/meta-llama/Llama-3.2-3B) reports 58
with five examples. Qwen2.5-7B answers 74.25% of the MMLU items, or 75.46%
averaged over the subjects, and the [Qwen2.5
report](https://arxiv.org/abs/2412.15115) gives 74.2 with five examples. It
solves 81.1% of GSM8K with the eight examples used here; the report gives
85.4% with four examples of its own. Qwen3-8B answers 74.96% of the MMLU
items, or 76.88% averaged over the subjects, and the [Qwen3
report](https://arxiv.org/abs/2505.09388) gives 76.89 for its base model. It
solves 88.9% of GSM8K; the report gives 89.84 for the base model with four
examples.

### Qwen2.5-7B

| task | cell | accuracy | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|
| GSM8K, 1,319 items | 16-bit model | 81.12% | reference | | | | |
| GSM8K, 1,319 items | int8 weights | 80.97% | -0.15 | -1.26 to +0.96 | 29 | 27 | 0.89 |
| GSM8K, 1,319 items | asymmetric KV | 82.18% | +1.06 | -0.13 to +2.25 | 25 | 39 | 0.10 |
| GSM8K, 1,319 items | certified head | 79.83% | -1.29 | -2.31 to -0.27 | 32 | 15 | 0.02 |
| GSM8K, 1,319 items | int8 weights + asymmetric KV | 81.35% | +0.23 | -1.14 to +1.60 | 41 | 44 | 0.83 |
| GSM8K, 1,319 items | all three | 80.97% | -0.15 | -1.53 to +1.23 | 44 | 42 | 0.91 |
| MMLU, 14,042 items | 16-bit model | 74.25% | reference | | | | |
| MMLU, 14,042 items | int8 weights | 74.12% | -0.13 | -0.31 to +0.05 | 95 | 77 | 0.19 |
| MMLU, 14,042 items | asymmetric KV | 74.18% | -0.06 | -0.23 to +0.11 | 79 | 70 | 0.51 |
| MMLU, 14,042 items | certified head | 74.28% | +0.04 | -0.14 to +0.21 | 75 | 80 | 0.75 |
| MMLU, 14,042 items | int8 weights + asymmetric KV | 74.04% | -0.21 | -0.39 to -0.03 | 99 | 70 | 0.03 |
| MMLU, 14,042 items | all three | 74.17% | -0.08 | -0.27 to +0.11 | 100 | 89 | 0.47 |

### Llama-3.2-3B

| task | cell | accuracy | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|
| GSM8K, 1,319 items | 16-bit model | 29.42% | reference | | | | |
| GSM8K, 1,319 items | int8 weights | 29.72% | +0.30 | -0.97 to +1.58 | 35 | 39 | 0.73 |
| GSM8K, 1,319 items | asymmetric KV | 30.17% | +0.76 | -0.52 to +2.04 | 32 | 42 | 0.30 |
| GSM8K, 1,319 items | certified head | 29.64% | +0.23 | -1.16 to +1.61 | 42 | 45 | 0.83 |
| GSM8K, 1,319 items | int8 weights + asymmetric KV | 29.26% | -0.15 | -1.48 to +1.18 | 41 | 39 | 0.91 |
| GSM8K, 1,319 items | all three | 29.26% | -0.15 | -1.74 to +1.43 | 58 | 56 | 0.93 |
| MMLU, 14,042 items | 16-bit model | 56.57% | reference | | | | |
| MMLU, 14,042 items | int8 weights | 56.57% | +0.01 | -0.25 to +0.27 | 172 | 173 | 1.00 |
| MMLU, 14,042 items | asymmetric KV | 56.49% | -0.08 | -0.35 to +0.19 | 188 | 177 | 0.60 |
| MMLU, 14,042 items | certified head | 56.71% | +0.14 | -0.14 to +0.42 | 190 | 210 | 0.34 |
| MMLU, 14,042 items | int8 weights + asymmetric KV | 56.66% | +0.09 | -0.19 to +0.38 | 202 | 215 | 0.56 |
| MMLU, 14,042 items | all three | 56.77% | +0.20 | -0.12 to +0.52 | 251 | 279 | 0.24 |

### Qwen3-8B

| task | cell | accuracy | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|
| GSM8K, 1,319 items | 16-bit model | 88.93% | reference | | | | |
| GSM8K, 1,319 items | int8 weights | 90.30% | +1.36 | +0.48 to +2.25 | 9 | 27 | 0.004 |
| GSM8K, 1,319 items | asymmetric KV | 88.48% | -0.45 | -1.24 to +0.33 | 17 | 11 | 0.34 |
| GSM8K, 1,319 items | certified head | 89.76% | +0.83 | +0.22 to +1.44 | 3 | 14 | 0.01 |
| GSM8K, 1,319 items | int8 weights + asymmetric KV | 89.46% | +0.53 | -0.35 to +1.41 | 14 | 21 | 0.31 |
| GSM8K, 1,319 items | all three | 89.39% | +0.45 | -0.41 to +1.32 | 14 | 20 | 0.39 |
| MMLU, 14,042 items | 16-bit model | 74.96% | reference | | | | |
| MMLU, 14,042 items | int8 weights | 74.94% | -0.02 | -0.18 to +0.13 | 63 | 60 | 0.86 |
| MMLU, 14,042 items | asymmetric KV | 74.98% | +0.01 | -0.14 to +0.17 | 59 | 61 | 0.93 |
| MMLU, 14,042 items | certified head | 74.98% | +0.02 | -0.07 to +0.11 | 18 | 21 | 0.75 |
| MMLU, 14,042 items | int8 weights + asymmetric KV | 75.03% | +0.07 | -0.10 to +0.25 | 74 | 84 | 0.47 |
| MMLU, 14,042 items | all three | 75.05% | +0.09 | -0.09 to +0.26 | 73 | 85 | 0.38 |

"Lost" counts the items that the 16-bit model answers correctly and the cell
does not; "gained" counts the reverse. The interval is the 95% interval of
the paired difference in accuracy points. The p-value is the exact McNemar
test on the lost and gained counts. Llama-3.2-3B and Qwen2.5-7B are the base
models, not the instruction-tuned ones, so their accuracy level is lower
than chat-model reports. Qwen3-8B is the released chat model, given the same
plain few-shot prompt.

The bricks do change single answers. An item flips when one of two cells
answers it correctly and the other does not. Against the 16-bit model, 2.5%
to 3.8% of the MMLU questions flip on Llama-3.2-3B, 1.1% to 1.3% on
Qwen2.5-7B and 0.3% to 1.1% on Qwen3-8B. On GSM8K, 3.6% to 8.6% of the
problems flip on the first two models and 1.3% to 2.7% on Qwen3-8B. In 26 of
the 30 cells the counts of lost and gained items are consistent with an even
split, which is what a small perturbation does to items that the model
answers by a narrow margin.

The test resolves about 0.1 to 0.3 points on MMLU and 0.6 to 1.6 points on
GSM8K; a smaller effect would not show. On Qwen2.5-7B every cell with int8
weights or the asymmetric cache is below the 16-bit model on MMLU, by 0.06
to 0.21 points, and the interval of one of these cells excludes zero. With
two other int8 group sizes, the cell with int8 weights alone and the cell
with the asymmetric cache added are from 0.05 points below to 0.12 points
above; the table of roundings below gives them. On GSM8K the same cells have
both signs, from 0.15 points below to 1.06 points above. For the full stack
the test cannot exclude a loss of 0.27 points on MMLU and 1.5 points on
GSM8K.

On Llama-3.2-3B the differences have both signs, and for the full stack the
test cannot exclude a loss of 0.12 points on MMLU and 1.7 points on GSM8K.

On Qwen3-8B the five MMLU cells are within 0.09 points of the 16-bit model,
and for the full stack the test cannot exclude a loss of 0.09 points. On
GSM8K the full stack is 0.45 points above the 16-bit model, and the test
cannot exclude a loss of 0.41 points. The asymmetric cache alone is the only
cell of that table below the 16-bit model, by 0.45 points, and the test
cannot exclude a loss of 1.2 points.

### A test of each table as a whole

The comparisons of one table share the 16-bit cell, so they are not
independent. One test per table does not have this problem. It asks if all
cells of the table have the same accuracy, and it makes no assumption on how
the cells depend on each other.

| table | cells | lowest cell | highest cell | range, points | p, equal accuracy |
|---|---:|---|---|---:|---:|
| Qwen2.5-7B, GSM8K | 6 | certified head, 79.83% | asymmetric KV, 82.18% | 2.35 | 0.007 |
| Qwen2.5-7B, MMLU | 6 | int8 weights + asymmetric KV, 74.04% | certified head, 74.28% | 0.24 | 0.20 |
| Llama-3.2-3B, GSM8K | 6 | int8 weights + asymmetric KV, 29.26% | asymmetric KV, 30.17% | 0.91 | 0.80 |
| Llama-3.2-3B, MMLU | 6 | asymmetric KV, 56.49% | all three, 56.77% | 0.28 | 0.67 |
| Qwen3-8B, GSM8K | 6 | asymmetric KV, 88.48% | int8 weights, 90.30% | 1.82 | 0.003 |
| Qwen3-8B, MMLU | 6 | int8 weights, 74.94% | all three, 75.05% | 0.11 | 0.87 |

The test is the Wald test of equal accuracy of the cells on paired items
(Bhapkar's test); its degrees of freedom are the number of cells minus one.
The range is the accuracy of the highest cell minus the accuracy of the
lowest cell.

Four tables show no difference among their cells. The two GSM8K tables of
the Qwen models do, with p 0.007 and p 0.003; after a correction for the six
tables these are 0.04 and 0.02. The value for Qwen2.5-7B is at the limit:
Cochran's Q test, which assumes that all pairs of cells depend on each other
equally, gives 0.011 for it, or 0.06 after the correction, and 0.0005 for
Qwen3-8B. In both tables the largest difference is between two cells with
bricks, and the 16-bit cell is between them. On Qwen2.5-7B the asymmetric
cache alone solves 2.35 points more than the certified head alone: of the 65
problems that only one of the two cells solves, it solves 48. On Qwen3-8B
int8 weights alone solve 1.82 points more than the asymmetric cache alone:
of the 42 problems that only one of the two solves, they solve 33. The
asymmetric cache is the highest cell of one table and the lowest cell of the
other.

After the correction these p-values are 0.04 and 0.02, so the test does not
exclude chance in the sample of test problems as the cause of the two
ranges. It also does not tell what the cause is. A cell is one set of
rounded numbers on one GPU. The test is evidence that two such sets differ
in GSM8K accuracy on the test problems; it does not show that a brick is the
cause. On MMLU the control of the first loss below gives the scale for one
cell: four roundings of the same pair of bricks span 0.33 points, from
74.04% to 74.37%, which is more than the 0.24 points between the lowest and
the highest cell of that table. The intervals in the tables cover the sample
of items and not the choice of rounding. On GSM8K the scale is larger: three
group sizes of one int8 cell of Qwen3-8B span 1.29 points, and two FP8 casts
of one cell of Llama-3.2-3B differ by 1.29 points. A difference of 1 to 2
points between two cells of a Qwen model is therefore not, alone, evidence
about a brick.

A control for these two tables runs the cells in question on other GSM8K
problems, which are training problems that are not prompt examples: the
16-bit cell, the certified head and the asymmetric cache on 3,957 problems
for Qwen2.5-7B, and the same three cells and the cell with int8 weights on
2,638 problems for Qwen3-8B. The rule for the test was published before the
cells with the asymmetric cache ran. If the test rejects equal accuracy on
the other problems and the same cells are the lowest and the highest, the
differences belong to the cells. If it rejects equal accuracy with other
cells at the two ends, the cells differ and their order depends on the set
of problems. If the test finds no difference there, the differences of the
test tables are not reproduced.

| model | GSM8K problems | accuracy of each cell | lowest cell | highest cell | range, points | p, equal accuracy |
|---|---|---|---|---|---:|---:|
| Qwen2.5-7B | 1,319 test problems, the run in the table | 16-bit model 81.12%; asymmetric KV 82.18%; certified head 79.83% | certified head | asymmetric KV | 2.35 | <0.001 |
| Qwen2.5-7B | 1,319 test problems, earlier run on the W7900 | 16-bit model 81.43%; asymmetric KV 80.82%; certified head 80.52% | certified head | 16-bit model | 0.91 | 0.27 |
| Qwen2.5-7B | 3,957 other problems | 16-bit model 87.54%; asymmetric KV 87.36%; certified head 87.82% | asymmetric KV | certified head | 0.45 | 0.29 |
| Qwen3-8B | 1,319 test problems, the run in the table | 16-bit model 88.93%; int8 weights 90.30%; asymmetric KV 88.48%; certified head 89.76% | asymmetric KV | int8 weights | 1.82 | <0.001 |
| Qwen3-8B | 2,638 other problems | 16-bit model 92.38%; int8 weights 92.15%; asymmetric KV 92.72%; certified head 92.30% | int8 weights | asymmetric KV | 0.57 | 0.24 |

The test of equal accuracy over the cells that are measured on the other
problems. The first row of a model gives these cells in the run of the task
table. The cells were selected because two of them are the lowest and the
highest cell of that table, so the p-value of the first row overstates the
evidence. The other rows have no such selection. The earlier run of
Qwen2.5-7B is the W7900 run of the controls below: another GPU, batches of
32 prompts and one FP8 scale per value tensor. For Qwen3-8B the task table
ran on the W7900 in batches of 32 prompts, and the other problems on the RTX
4090 in batches of 8.

The control of Qwen2.5-7B is done, and it does not reproduce the differences
of that table. On the 3,957 other problems the test finds no difference
among the three cells (p 0.29). The cells are within 0.45 points, and their
order is reversed: the certified head is the highest cell and the asymmetric
cache is the lowest. The asymmetric cache changes the text of 1,316 of the
3,957 completions and the outcome of 151 problems, with 79 lost and 72
gained. Against the certified head it is 0.45 points below, with a 95%
interval from 1.09 points below to 0.18 points above. On the test problems
it is 2.35 points above, which is far outside that interval. By the rule,
the differences among the cells of the Qwen2.5-7B table are not reproduced.

An earlier run of Qwen2.5-7B gives a second view of its table, which was not
planned as a control. It scored the same three cells on the test problems
with other arithmetic: another GPU, another batch size and another FP8 cast.
The test finds no difference among the cells there either (p 0.27). The
asymmetric cache is 0.61 points below the 16-bit cell in that run, with an
interval that contains zero. Its high result in the task table repeats
neither on the same problems with other arithmetic nor on other problems.
The certified head is below the 16-bit cell in both runs of the test
problems, by 1.29 and 0.91 points, and 0.28 points above it on the other
problems. The other problems are training problems, and the model may have
seen them. For the certified head the evidence therefore cannot tell the
sample of test problems from a loss that exists only on problems the model
has not seen. The next subsection gives the control of the certified head
and the rules for the single cells whose interval against the 16-bit model
excludes zero.

The control of Qwen3-8B is done too, and it does not reproduce the
differences of that table. On the 2,638 other problems the test finds no
difference among the four cells (p 0.24). The cells are within 0.57 points,
and their order is reversed: int8 weights are the lowest cell and the
asymmetric cache is the highest. Of the 63 problems that only one of these
two cells solves, the asymmetric cache solves 39. On the test problems int8
weights solve 33 of the 42 such problems. By the rule, the differences among
the cells of the Qwen3-8B table are not reproduced. This control changes two
things at once: the problems, and the GPU with its batch size.

Two causes remain for the range of each table: chance in the sample of test
problems, or a difference that exists only on problems that the model has
not seen. The controls cannot separate the two, because the other problems
are training problems. For Qwen3-8B the arithmetic of the run on the W7900
is a third possible cause, and the repeat on the second GPU supports it:
there the 16-bit cell, int8 weights and the certified head show no
difference (p 0.45), where the same three cells give p 0.003 on the W7900.
The first and the third cause say nothing about a brick. The second would
matter to a user, and the evidence here cannot exclude it.

### The four intervals that exclude zero

With 30 comparisons at the 95% level, one or two intervals are expected to
exclude zero when no cell differs from the 16-bit model. Four do: two losses
and two gains. If the comparisons were independent, four or more would occur
in about one set of 16. They are not independent: the cells of one table
share the 16-bit cell, and the two gains are in one table. With a Bonferroni
correction over the 30 comparisons none of the four is significant: the
smallest p-value becomes 0.12. Three of the four are in the two GSM8K tables
whose cells differ among themselves in the test above. Each of the four has
a control run. The four are done, and none reproduces its difference.

The two gains are in the GSM8K table of Qwen3-8B. int8 weights solve 90.30%
of the problems against 88.93% for the 16-bit model, with 27 problems gained
and 9 lost (p 0.004). The certified head alone solves 89.76%, with 14 gained
and 3 lost (p 0.013). A second run of the 16-bit cell on the same GPU gives
the same outcome on all 1,319 problems, so the gains are not a variation of
the reference from run to run.

The two cells are not independent evidence. They share the 16-bit cell, and
9 of the 14 problems that the certified head gains are among the 27 that
int8 weights gain; about 3 would be common if the two sets were independent.
The gains do not add. The full stack has both bricks and solves 89.39%, with
20 problems gained and 14 lost. It is 1.29 points below the sum of the
differences of its three bricks alone, with a 95% interval from 2.59 points
below to 0.01 points above. In this table the outcome of 65 problems differs
among the six cells. The 16-bit cell solves 25 of the 65, and the five cells
with bricks solve 19, 31, 32, 36 and 43.

Two readings fit these counts. In the first, a difference belongs to one set
of rounded numbers: this set of int8 weights solves more of the problems
that the model solves by a narrow margin, this FP8 cast of the values solves
fewer, and another set would land elsewhere. In the second, a brick raises
GSM8K accuracy on this model. Rounding the weights is not expected to raise
accuracy, and the other models do not show it on this task: int8 weights are
0.3 points above the 16-bit model on Llama-3.2-3B and 0.15 points below it
on Qwen2.5-7B. On MMLU the same weights are level with the 16-bit model on
Qwen3-8B: 74.94% against 74.96%, with 63 questions lost and 60 gained. For
the certified head a gain has a possible cause, because the float32 logits
are the more exact ones. But the same head is level with the 16-bit model on
the MMLU questions of this model, 74.98% against 74.96% with 18 questions
lost and 21 gained, and it is 1.29 points below on the GSM8K test problems
of Qwen2.5-7B. The task tables alone do not tell the two readings apart.

Two controls test the gains, and two more runs ask where they come from. The
control on other problems runs the 16-bit cell, the certified head, the
asymmetric cache and int8 weights on the 2,638 other GSM8K problems. It runs
on the RTX 4090 in batches of 8 prompts, so it changes the problems, the GPU
and the batch size. The group-size control runs int8 weights with two other
group sizes on the W7900, which round the same weights to other grids. A
repeat of the test problems on the RTX 4090, with the 16-bit cell, the
certified head and int8 weights, tells if a gain that the control on other
problems does not reproduce belongs to the test problems or to the
arithmetic of the run on the W7900. A run with other batch sizes is
described below. The rules were set before the runs. A gain is not
reproduced if the interval on the other problems contains zero. A gain of
the certified head that returns on the other problems, with an interval that
excludes zero, is a property of the head on this model. A gain of int8
weights is a property of the brick on this model only if it returns on the
other problems and with both other group sizes. If it returns on the other
problems and not with the other group sizes, it belongs to one set of int8
weights.

The control on other problems does not reproduce either gain. On the 2,638
other problems the 16-bit model solves 92.38%. int8 weights solve 92.15%,
with 31 problems lost and 25 gained (p 0.50). They are 0.23 points below,
with a 95% interval from 0.78 points below to 0.33 points above. The
certified head solves 92.30%, with 17 problems lost and 15 gained (p 0.86).
It is 0.08 points below, with an interval from 0.50 points below to 0.34
points above. Both intervals contain zero, and both exclude a gain of the
size seen on the test problems. By the rule, neither gain is reproduced.

| model | cell | GSM8K problems | 16-bit model | cell | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | int8 weights | 1,319 test problems, the run in the table | 88.93% | 90.30% | +1.36 | +0.48 to +2.25 | 9 | 27 | 0.004 |
| Qwen3-8B | int8 weights | 2,638 other problems | 92.38% | 92.15% | -0.23 | -0.78 to +0.33 | 31 | 25 | 0.50 |
| Qwen3-8B | certified head | 1,319 test problems, the run in the table | 88.93% | 89.76% | +0.83 | +0.22 to +1.44 | 3 | 14 | 0.01 |
| Qwen3-8B | certified head | 2,638 other problems | 92.38% | 92.30% | -0.08 | -0.50 to +0.34 | 17 | 15 | 0.86 |
| Qwen3-8B | asymmetric KV | 1,319 test problems, the run in the table | 88.93% | 88.48% | -0.45 | -1.24 to +0.33 | 17 | 11 | 0.34 |
| Qwen3-8B | asymmetric KV | 2,638 other problems | 92.38% | 92.72% | +0.34 | -0.18 to +0.86 | 20 | 29 | 0.25 |

Each cell is compared with the 16-bit cell of the same run. The test
problems ran on one Radeon Pro W7900 in batches of 32 prompts. The other
problems ran on one RTX 4090 in batches of 8 prompts, at knlp commit
[`913f411b5`](https://github.com/mcgrof/knlp/commit/913f411b5). The rows of
the asymmetric cache belong to the control of the test per table above.

This control has two limits. It changes the GPU and the batch size together
with the problems, so it does not tell if the gains belong to the test
problems or to the arithmetic of the run on the W7900. The repeat on the RTX
4090 and the run with other batch sizes, both below, tell that. And the
other problems are training problems that the model may have seen: the
16-bit model solves 92.38% of them against 88.93% of the test problems.

The group-size control is done, and its result is mixed. With group size 64
the gain does not return: int8 weights solve 89.01% of the test problems
against 88.93% for the 16-bit model, with 10 problems lost and 11 gained.
The difference is 0.08 points, with a 95% interval from 0.61 points below to
0.76 points above. With group size 256 the gain returns: int8 weights solve
89.84%, with 8 problems lost and 20 gained (p 0.04). The difference is 0.91
points, with an interval from 0.13 to 1.69 points above. The mean of these
two group sizes, which were not selected for their result, is 0.49 points
above the 16-bit model, with an interval from 0.11 points below to 1.09
points above. By the rule, the gain is not a property of the int8 brick on
this model: it does not return with both group sizes, and it does not return
on the other problems.

The three group sizes gain mostly the same problems. Of the 20 problems that
group size 256 gains, 16 are among the 27 that group size 128 gains, and so
are 10 of the 11 that group size 64 gains. The certified head gains 14
problems, and 9 of them are among the same 27. Every one of these
comparisons uses the same 16-bit cell, which suggests a third reading: the
16-bit cell itself fails by chance a number of test problems that the model
decides by a narrow margin, and most small changes of the arithmetic then
gain against it, on the same problems. That would also explain why the gains
of int8 weights and of the certified head do not add. The second reading, in
the form that fits these counts, is that a coarse int8 grid raises GSM8K
accuracy on this model. The control on other problems does not support it:
there the 16-bit cell has other outcomes, and int8 weights with group size
128 do not gain against it. A second run of group size 128 on the same GPU
gives the same outcome on every problem as the run in the table, so the gain
is not a variation from run to run.

A second run of the certified-head cell also gives the same outcome on every
problem, and its completions show what the head changes. The two cells write
different text for 364 of the 1,319 problems (27.6%). At the first token
that differs, the token of the 16-bit head has the lower index in all 364
problems, which is what a tie of the largest 16-bit logits gives. Both cells
solve 302 of the 364 problems and neither solves 45; 14 are gained and 3 are
lost. int8 weights change the text of 440 to 469 completions, by group size.
At the first token that differs, the lower index is with the 16-bit cell in
about half of them, 232 of 469 with group size 128, which is what a change
of the logits with no preferred direction gives. On the other problems the
head changes the text of 769 of the 2,638 completions, again with the lower
index on the side of the 16-bit head in all of them, and the outcome of 32
problems: 17 lost and 15 gained.

A run with other batch sizes tests the third reading directly. It runs the
16-bit cell on the test problems in batches of 16 and of 24 prompts in place
of 32, on the same GPU. The model and the prompts do not change, and there
is no brick; only the padding of each prompt changes, and with it the
arithmetic. The rule was set before the runs. If the mean of these variants
is above the 16-bit cell of the table, with an interval that excludes zero,
that cell is a low draw, and the two gains are not evidence about a brick.
If the interval contains zero, this run gives no support to the third
reading. A variant that changes the outcome of fewer than 10 problems is too
small a change to test the reading.

The run gives no support to the third reading. In batches of 16 the 16-bit
cell solves 89.08% and the outcome of 8 problems changes, so by the rule
that variant is too small a change. In batches of 24 it solves 89.16%, with
7 problems lost and 10 gained. That is 0.23 points above the cell of the
table, with a 95% interval from 0.39 points below to 0.84 points above,
which contains zero. The three 16-bit cells are within 0.23 points of each
other, and the cell of the table is the lowest of the three. Against the
mean of the three, int8 weights with group size 128 are 1.24 points above,
with an interval from 0.40 to 2.07 points, and the certified head is 0.71
points above, with an interval from 0.09 to 1.33 points. A change of the
batch size is a smaller change than a brick: it alters the text of 133 and
156 of the 1,319 completions, where int8 weights alter 440 to 469.

The repeat of the test problems on the RTX 4090 is done, and the gains do
not return there. In batches of 8 prompts on that GPU the 16-bit cell solves
89.23%. int8 weights solve 89.76%, with 12 problems lost and 19 gained (p
0.28). They are 0.53 points above, with a 95% interval from 0.30 points
below to 1.36 points above. The certified head solves 89.39%, with 11
problems lost and 13 gained (p 0.84). It is 0.15 points above, with an
interval from 0.58 points below to 0.88 points above. Both intervals contain
zero, so by the rule of every control here the gains are not reproduced:
they do not follow the test problems, and they belong to the arithmetic of
the run on the W7900. The test of equal accuracy over the three cells
agrees: p 0.45 on the RTX 4090 against p 0.003 on the W7900.

| Qwen3-8B, 1,319 test problems | 16-bit | int8 weights | Certified head |
|---|---|---|---|
| W7900, batches of 32, the task table | 88.93% | 90.30%, 1.36 points above (0.48 to 2.25 above) | 89.76%, 0.83 points above (0.22 to 1.44 above) |
| RTX 4090, batches of 8 | 89.23% | 89.76%, 0.53 points above (0.30 below to 1.36 above) | 89.39%, 0.15 points above (0.58 below to 0.88 above) |

Each cell with a brick is compared with the 16-bit cell of the same run; the
range in parentheses is the 95% interval of the difference. Both runs use
int8 group size 128 and the direct FP8 cast. The RTX 4090 run is at knlp
commit [`913f411b5`](https://github.com/mcgrof/knlp/commit/913f411b5).

This run has a limit too. Both differences on the second GPU are positive,
and neither interval excludes a gain of the size seen on the W7900, so a
smaller gain on these test problems is not excluded. Of the 27 problems that
int8 weights gain on the W7900, 11 are among the 19 that they gain on the
RTX 4090. The four 16-bit cells of the test problems, with three batch sizes
on two GPUs, solve 88.93% to 89.23%, and the cell of the task table is the
lowest of the four.

The state of the two gains is this. They repeat in the arithmetic of the run
on the W7900: a second run gives the same outcome on every problem, and
other batch sizes of the 16-bit cell do not remove them. They are not
reproduced on 2,638 other problems, and they are not reproduced on the same
test problems in the arithmetic of a second GPU. The second and the third
reading have no support. The first reading fits: a gain belongs to one set
of rounded numbers, here one int8 grid or one head in the arithmetic of one
GPU. Two points stay open. The first reading does not explain why two of the
three group sizes gain on mostly the same problems, and the run on the
second GPU does not exclude a smaller gain on the test problems. None of the
four intervals that exclude zero is significant after the correction for the
30 comparisons, and the result for the full stack does not depend on them:
its interval contains zero on both tasks.

| model and task | cell | rounding | accuracy | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, GSM8K | int8 weights | group size 128, the run in the table | 90.30% | +1.36 | +0.48 to +2.25 | 9 | 27 | 0.004 |
| Qwen3-8B, GSM8K | int8 weights | group size 128, second run | 90.30% | +1.36 | +0.48 to +2.25 | 9 | 27 | 0.004 |
| Qwen3-8B, GSM8K | int8 weights | group size 64 | 89.01% | +0.08 | -0.61 to +0.76 | 10 | 11 | 1.00 |
| Qwen3-8B, GSM8K | int8 weights | group size 256 | 89.84% | +0.91 | +0.13 to +1.69 | 8 | 20 | 0.04 |
| Qwen3-8B, GSM8K | int8 weights | mean of the three roundings | | +0.78 | +0.14 to +1.43 | | | |
| Qwen3-8B, GSM8K | int8 weights | mean of the two without the run in the table | | +0.49 | -0.11 to +1.09 | | | |

Each row is the cell with int8 weights in a run of the 1,319 GSM8K test
problems on the same Radeon Pro W7900, in batches of 32 prompts. The group
size is the number of weights that share one int8 scale. The run with group
size 64 measured the 16-bit cell again, with the same outcome on every
problem. The second run of group size 128 is a repeat and not another
rounding, so the mean rows leave it out. A mean row gives the mean of the
paired differences over the group sizes that its label names.

The first loss: int8 weights with the asymmetric cache on Qwen2.5-7B answer
74.04% of the MMLU questions against 74.25%, with 99 questions lost and 70
gained (p 0.03). Other roundings of the same cell do not reproduce the loss.
The control was defined before it ran. It measures the same cell with int8
group sizes 64 and 256, which round the same weights to other grids. The
rule: if every rounding is below the 16-bit model and the mean is near 0.2
points, the pair of bricks has a real cost; if the signs are mixed or the
mean is near zero, the 0.21 points belong to one rounding.

The table below gives four roundings of the cell: the run of the task table,
the same weights with one FP8 scale per value tensor, and the two other
group sizes. Three of the four are below the 16-bit model, by 0.21, 0.07 and
0.05 points, and the cell with group size 64 is 0.12 points above it. The
signs are mixed. The mean of the four is 0.05 points below the 16-bit model,
with a 95% interval from 0.19 points below to 0.09 points above. The run of
the task table was selected for its result and the three others were not;
their mean is 0.00 points, with an interval from 0.14 points below to 0.14
points above. The loss does not follow the coarseness of the grid: group
size 256 has one scale for twice as many weights as group size 128, and it
is 0.05 points below the 16-bit model. Fewer than half of the 99 lost
questions are wrong again with any other rounding: 36 to 48 of them. int8
weights alone give the same picture: 0.13 points below with group size 128,
0.01 points below with 64 and 0.01 points above with 256.

By the rule, the 0.21 points belong to one rounding and are not a cost of
the pair of bricks. The control does not prove a cost of zero: it cannot
exclude a mean loss of 0.14 points. The correction over the five cells of
this model and task, which is the rule that `make fdec-report` applies, gave
the same answer for the run of the table (p 0.15).

| model and task | cell | rounding | accuracy | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B, MMLU | int8 weights | group size 128, the run in the table | 74.12% | -0.13 | -0.31 to +0.05 | 95 | 77 | 0.19 |
| Qwen2.5-7B, MMLU | int8 weights | group size 64 | 74.24% | -0.01 | -0.18 to +0.16 | 75 | 74 | 1.00 |
| Qwen2.5-7B, MMLU | int8 weights | group size 256 | 74.26% | +0.01 | -0.17 to +0.19 | 83 | 84 | 1.00 |
| Qwen2.5-7B, MMLU | int8 weights | mean of the three roundings | | -0.04 | -0.19 to +0.11 | | | |
| Qwen2.5-7B, MMLU | int8 weights | mean of the two without the run in the table | | +0.00 | -0.16 to +0.16 | | | |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | group size 128, the run in the table | 74.04% | -0.21 | -0.39 to -0.03 | 99 | 70 | 0.03 |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | group size 128, one FP8 scale per tensor | 74.18% | -0.07 | -0.25 to +0.11 | 91 | 81 | 0.49 |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | group size 64 | 74.37% | +0.12 | -0.06 to +0.30 | 75 | 92 | 0.22 |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | group size 256 | 74.20% | -0.05 | -0.23 to +0.13 | 86 | 79 | 0.64 |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | mean of the four roundings | | -0.05 | -0.19 to +0.09 | | | |
| Qwen2.5-7B, MMLU | int8 weights + asymmetric KV | mean of the three without the run in the table | | +0.00 | -0.14 to +0.14 | | | |

Each row is one cell of a run of the 14,042 MMLU questions on the same RTX
4090. The group size is the number of weights that share one int8 scale. The
row with one FP8 scale per tensor has the int8 weights of the run in the
table and another cast of the cached values. The 16-bit cell answers every
question the same way in the four runs. A mean row gives the mean of the
paired differences over the roundings of that cell.

The second loss: the certified head alone on Qwen2.5-7B solves 79.83% of
GSM8K against 81.12%, with 32 problems lost and 15 gained (p 0.019). This
cell changes no weight and no cached value. The certified head returns the
token with the largest float32 logit, and the 16-bit head returns the token
with the largest 16-bit logit. The two heads differ only where the largest
16-bit logits tie; the 16-bit head then returns the token with the lower
index. A check on Qwen2.5-0.5B agrees: the two heads select different tokens
at 59 of 6,583 prompt positions, and each of the 59 is such a tie. A real
effect would therefore not be a loss of information, because the float32
logits are the more exact ones. It would mean that the token with the lower
index is the better choice at a tie on this model and task.

The evidence is mixed. An earlier run of the same two cells on the W7900 has
the certified head 0.91 points below the 16-bit model (34 lost, 22 gained, p
0.14); 18 problems flip in both runs. In the run of the table, the full
stack differs from the cell with int8 weights and the asymmetric cache only
by the head, and it is 0.38 points below that cell (31 lost, 26 gained). On
MMLU the certified head is 0.04 points above the 16-bit model on Qwen2.5-7B,
and on Llama-3.2-3B it is 0.14 and 0.23 points above on the two tasks. On
Qwen3-8B it is 0.02 points above on MMLU and 0.83 points above on GSM8K,
which is the second gain above. With a Bonferroni correction over the five
cells of this model and task, the loss is not significant (p 0.09).

The control does not reproduce this loss. It ran the same two cells on 3,957
other GSM8K problems, on the same GPU with the same batch size. The other
problems are the first 3,957 training problems of GSM8K after the eight
prompt examples. The rule was set before the run: a loss with an interval
that excludes zero is a property of the head on this model, and an interval
that contains zero means that the loss is not reproduced. On the other
problems the certified head solves 87.82% against 87.54% for the 16-bit
model, with 34 problems lost and 45 gained (p 0.26). It is 0.28 points
above, with an interval from 0.16 points below to 0.72 points above. The
interval contains zero, and it excludes a loss of the size seen on the test
problems.

| model | cell | GSM8K problems | 16-bit model | cell | difference, points | 95% interval | lost | gained | p |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | certified head | 1,319 test problems, the run in the table | 81.12% | 79.83% | -1.29 | -2.31 to -0.27 | 32 | 15 | 0.02 |
| Qwen2.5-7B | certified head | 3,957 other problems | 87.54% | 87.82% | +0.28 | -0.16 to +0.72 | 34 | 45 | 0.26 |
| Qwen2.5-7B | asymmetric KV | 1,319 test problems, the run in the table | 81.12% | 82.18% | +1.06 | -0.13 to +2.25 | 25 | 39 | 0.10 |
| Qwen2.5-7B | asymmetric KV | 3,957 other problems | 87.54% | 87.36% | -0.18 | -0.79 to +0.43 | 79 | 72 | 0.63 |

Each cell is compared with the 16-bit cell of the same run, first on the
test problems of the table above and then on the other problems. Both runs
used one RTX 4090 and batches of 8 prompts. The rows of the asymmetric cache
belong to the control of the test per table above. The run on the other
problems is at knlp commit
[`913f411b5`](https://github.com/mcgrof/knlp/commit/913f411b5), which adds
the choice of the problem set to the tool.

The completions of this run show what the head changes. The two cells write
different text for 864 of the 3,957 problems (21.8%). At the first token
that differs, the token of the 16-bit head has the lower index in all 864
problems, which is what a tie of the largest 16-bit logits gives. Both cells
solve 688 of the 864 problems and neither solves 97; 34 are lost and 45 are
gained. A tie changes the wording of a solution far more often than its
answer, and on these problems neither choice at a tie is better within the
resolution of the control, which is 0.44 points.

The control has one limit. The other problems are training problems of the
dataset, and the model may have seen them: the 16-bit model solves 87.54% of
them against 81.12% of the test problems, and the head changes the outcome
of 2.0% of them against 3.6% of the test problems. A loss that exists only
on problems the model has not seen would not show in this control. The test
problems alone do not establish such a loss. The comparison was selected
among all comparisons of this section because its interval excludes zero,
and it is not significant after a correction.

### Controls: how much does a rounding change do?

Four comparisons give the scale for these differences. None of them changes
a weight or the storage format of the cache.

| what changes | model | task | items that flip | accuracy change, points |
|---|---|---|---:|---:|
| Second run of the 16-bit cell and of the int8 cell | Llama-3.2-3B | GSM8K | 0 of 1,319 in each cell | 0.00 |
| Second run of the 16-bit cell and of the int8 cell | Llama-3.2-3B | MMLU | 0 of 14,042 in each cell | 0.00 |
| Second run of the 16-bit cell and of the int8 cell | Qwen2.5-7B | MMLU | 0 of 14,042 in each cell | 0.00 |
| Second run of the 16-bit cell and of the int8 cell | Qwen3-8B | GSM8K | 0 of 1,319 in each cell | 0.00 |
| 16-bit cell and int8 cell on another GPU, PyTorch version and batch size | Qwen2.5-7B | GSM8K | 58 and 56 of 1,319 (4.4% and 4.2%) | -0.30 and +0.45 |
| 16-bit cell and int8 cell on another GPU, PyTorch version and batch size | Qwen3-8B | GSM8K | 22 and 19 of 1,319 (1.7% and 1.4%) | +0.30 and -0.53 |
| float32 logits in place of 16-bit logits (certified head) | Qwen2.5-7B | GSM8K | 47 of 1,319 (3.6%) | -1.29 |
| float32 logits in place of 16-bit logits (certified head) | Qwen2.5-7B | MMLU | 155 of 14,042 (1.1%) | +0.04 |
| float32 logits in place of 16-bit logits (certified head) | Llama-3.2-3B | GSM8K | 87 of 1,319 (6.6%) | +0.23 |
| float32 logits in place of 16-bit logits (certified head) | Llama-3.2-3B | MMLU | 400 of 14,042 (2.8%) | +0.14 |
| float32 logits in place of 16-bit logits (certified head) | Qwen3-8B | GSM8K | 17 of 1,319 (1.3%) | +0.83 |
| float32 logits in place of 16-bit logits (certified head) | Qwen3-8B | MMLU | 39 of 14,042 (0.3%) | +0.02 |
| Direct FP8 cast of the values in place of one scale per tensor | Llama-3.2-3B | GSM8K | 83 of 1,319 (6.3%) | +1.29 |
| Direct FP8 cast of the values in place of one scale per tensor | Llama-3.2-3B | MMLU | 390 of 14,042 (2.8%) | -0.03 |
| Direct FP8 cast of the values in place of one scale per tensor | Qwen2.5-7B | MMLU | 157 of 14,042 (1.1%) | +0.08 |

The accuracy change is the second condition minus the first. The second run
used a later commit of the tool on the same GPU with the same batch size.
The second run of Qwen3-8B is on the W7900, and the other second runs are on
the RTX 4090. A row for another GPU compares two runs of the same cells and
gives the 16-bit cell and the int8 cell: for Qwen2.5-7B the earlier W7900
run and the RTX 4090 run of the table, and for Qwen3-8B the W7900 run of the
table and its repeat on the RTX 4090. The certified head is compared with
the 16-bit cell of the same run. The two FP8 casts are compared on the
asymmetric KV cell.

A second run of the same cell on the same GPU gives the same outcome on
every item, on the RTX 4090 and on the W7900, so a flip comes from changed
arithmetic and not from the run. A change of the GPU, with its PyTorch
version and batch size, changes the arithmetic. The 16-bit Qwen2.5-7B, with
no brick, answers 58 of the 1,319 GSM8K problems differently on the second
GPU (4.4%), and its accuracy moves by 0.3 points. The 16-bit Qwen3-8B
answers 22 problems differently on the second GPU (1.7%). A change of the
batch size alone changes 8 and 17 of its outcomes. The difference of a cell
from the 16-bit cell moves too: int8 weights are 0.91 points below the
16-bit model in the W7900 run and 0.15 points below in the RTX 4090 run.

The certified head changes no weight and no cached value; it replaces the
16-bit logits of the last position with float32 logits, and it still flips
1.3% to 6.6% of the GSM8K problems and 0.3% to 2.8% of the MMLU questions.
The two FP8 casts of the values differ by at most 0.12% in perplexity. On
Llama-3.2-3B they disagree on 6.3% of the GSM8K problems: the asymmetric
cache solves 28.9% with one cast and 30.2% with the other. One changed token
can change the rest of a greedy completion. On MMLU the two casts disagree
on 1.1% to 2.8% of the questions.

On Llama-3.2-3B and Qwen2.5-7B, int8 weights and the asymmetric cache, alone
or together, flip 4.2% to 6.4% of the GSM8K problems and move accuracy by
1.1 points or less. A change of GPU or of rounding does as much. The MMLU
counts agree: these cells flip 1.1% to 1.2% of the questions on Qwen2.5-7B
and 2.5% to 3.0% on Llama-3.2-3B, and a rounding change flips 1.1% and 2.8%.
On these two models, the count of flips cannot tell the effect of a brick
from the effect of a rounding change. Only the balance of lost and gained
items can. It differs from an even split in the four cells of the subsection
above. None of the four repeats on other problems, and the MMLU loss does
not repeat with other roundings of the same weights. The int8 gain of
Qwen3-8B does repeat on the same test problems with one of two other group
sizes.

### Do the bricks compose on task accuracy?

They do, within the resolution of the test, with one case at the limit. The
table gives the accuracy change of each combined cell minus the sum of the
changes of its bricks alone. Every interval contains zero. The interval of
the full stack of Qwen3-8B on GSM8K ends 0.01 points above zero: that cell
is 1.29 points below the sum of its bricks alone. The sum holds the two
single-brick gains of that table, and the full stack does not repeat them.
It is still 0.45 points above the 16-bit model.

| model | task | cell | cell minus sum of its bricks alone, points | 95% interval |
|---|---|---|---:|---|
| Qwen2.5-7B | GSM8K | int8 weights + asymmetric KV | -0.68 | -2.23 to +0.87 |
| Qwen2.5-7B | GSM8K | all three | +0.23 | -1.77 to +2.23 |
| Qwen2.5-7B | MMLU | int8 weights + asymmetric KV | -0.01 | -0.25 to +0.22 |
| Qwen2.5-7B | MMLU | all three | +0.08 | -0.25 to +0.40 |
| Llama-3.2-3B | GSM8K | int8 weights + asymmetric KV | -1.21 | -3.01 to +0.58 |
| Llama-3.2-3B | GSM8K | all three | -1.44 | -3.86 to +0.98 |
| Llama-3.2-3B | MMLU | int8 weights + asymmetric KV | +0.16 | -0.20 to +0.53 |
| Llama-3.2-3B | MMLU | all three | +0.13 | -0.35 to +0.61 |
| Qwen3-8B | GSM8K | int8 weights + asymmetric KV | -0.38 | -1.46 to +0.70 |
| Qwen3-8B | GSM8K | all three | -1.29 | -2.59 to +0.01 |
| Qwen3-8B | MMLU | int8 weights + asymmetric KV | +0.08 | -0.13 to +0.29 |
| Qwen3-8B | MMLU | all three | +0.07 | -0.16 to +0.30 |

## Cartridges as a brick

A cartridge is a KV prefix trained by self-study so that a frozen model
answers questions about a document without reading it. It shortens the KV
cache, so it is a byte movement brick for the KV pool. It was trained
against the 16-bit model, which raises two composition questions:
does it survive a quantized reader, and does it survive being stored
quantized.

The test scores two Qwen3-8B cartridges, trained on two LongHealth patient
records (patients 01 and 05), on 256 self-study conversations each. The
score is the trainer's own distillation loss against the full-document
teacher. The same cartridge is read in five ways, so the comparison is
paired and carries no training-to-training variance. The stored values are
cast to FP8 directly, as the [matrix](#the-fp8-cast-of-the-values) does.

| reader weights | cartridge storage | loss, patient 01 | loss, patient 05 |
|---|---|---:|---:|
| 16-bit | 16-bit keys and values | 0.015102 | 0.016170 |
| int8 | 16-bit keys and values | 0.015111 (+0.06%) | 0.016181 (+0.07%) |
| 16-bit | 16-bit keys, FP8 values | 0.015106 (+0.03%) | 0.016177 (+0.04%) |
| int8 | 16-bit keys, FP8 values | 0.015118 (+0.11%) | 0.016191 (+0.13%) |
| int8 | FP8 keys and values | 0.015310 (+1.38%) | 0.016385 (+1.33%) |
| 16-bit, no cartridge | none | 0.043067 | 0.045057 |
| int8, no cartridge | none | 0.043192 | 0.045195 |

With both bricks the loss is 0.11% and 0.13% above the 16-bit reading, with
95% intervals from 0.08% to 0.15% and from 0.09% to 0.16%. The cost of both
bricks minus the sum of the two costs alone is 0.02% of the loss for each
document, with intervals from -0.02% to +0.06% and from -0.01% to +0.05%.
Both intervals contain zero, so the two bricks compose within the resolution
of the test. [`scripts/fdec_cart_cells.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_cart_cells.py)
computes the intervals with a bootstrap over the packed sequences of the
test, 110 for patient 01 and 91 for patient 05. With one FP8 scale per value
tensor, which this page used before, the cost of both bricks is 0.10% and
0.11%. A second scoring of the 16-bit cartridge returns the same loss to
every digit with both readers, so the differences in the table do not come
from variation between runs.

The loss without a cartridge is 2.8 to 2.9 times the loss with it, with
either reader, so the cartridge keeps its value under int8 weights.
Symmetric FP8 keys still cost more than 1%, the same penalty the
[cartridge quantization study](cartridge-asymmetric-quantization.html)
found with a 16-bit reader.

These cartridges saw the scored conversations during training, so the loss
level is in-sample. The paired differences between readings do not depend
on that. The certified head is exact for any hidden state, so it needs no
separate cartridge test. The cartridge cells cover one model. The rule for
a new brick asks for two model families, so the cartridge is a candidate
brick and is not in the matrix.

A second candidate for the same pool now exists. A *store* keeps selected
cells of the record's own cache and codes them at 8-bit keys and 4-bit
values, with no training ([cartridges against
stores](cartridges-vs-stores.html)). On the LongHealth records it builds in
22 to 78 seconds per record, where a cartridge takes about 5 to 10
GPU-hours. From half of the cartridge's 16-bit bytes, the accuracy of the
store is equal to or above the accuracy of the cartridge on the three
readers that have one: the difference is inconclusive on two of them, and it
is 10 to 12.5 points in favour of the store on Qwen3-14B. At the coded size
of the cartridge the comparison is open: on Seed-OSS-36B the cartridge is
19.8 points ahead of the store with one selector, and the difference from
the store with another selector is inconclusive. Like the cartridge, the
store is a candidate and is not in the matrix. The test below reads it
with the bricks.

### A store read with the bricks

The [store page](cartridges-vs-stores.html) builds and reads its stores with
16-bit readers. This test reads a store with the bricks of this page, on two
readers from two model families: Qwen3-8B and Llama-3.1-8B-Instruct. A cell
is one subset of int8 weights and the K16/V8 cache. In each cell, the reader
with those bricks prefills the record, selects the cells to keep and writes
its own store. The selection is KVzip+ and the coder uses 8-bit keys and
4-bit values. The byte budget is 0.77 of a 16-bit prefix that holds 5% of
the rows of the record. A store file is 47 to 71 MB, which is 3.8% of the
16-bit cache of the whole record.

The read is the multiple-choice read of the store pipeline on LongHealth
patient records. The reader scores the answer text of each option, and its
answer is the option with the highest mean log-probability. Thinking is off,
and attention runs with float32 arithmetic as in the matrix. The read uses
no sampling, and the cells are compared question by question. Each question
is read with no record, with the whole record in the cache, and with the
store. The store page samples answers with thinking, so the two pages are
not the same measurement: for Qwen3-8B with the whole record, the store page
has 87.5% and this read has 80.0%.

| Reader | Bricks | No record | Whole record | Store | Interaction, points | Interaction, nats |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | no brick | 32 (40.0%) | 64 (80.0%) | 53 (66.3%) |  |  |
| Qwen3-8B | int8 weights | 32 (40.0%) | 64 (80.0%) | 56 (70.0%) | +3.75 (0.00 to +8.75) | -0.010 (-0.033 to +0.012) |
| Qwen3-8B | K16/V8 cache | 33 (41.3%) | 63 (78.8%) | 54 (67.5%) | +2.50 (-2.50 to +7.50) | -0.014 (-0.043 to +0.014) |
| Qwen3-8B | both | 30 (37.5%) | 63 (78.8%) | 53 (66.3%) | +1.25 (-2.50 to +6.25) | -0.015 (-0.040 to +0.009) |
| Llama-3.1-8B-Instruct | no brick | 27 (33.8%) | 62 (77.5%) | 49 (61.3%) |  |  |
| Llama-3.1-8B-Instruct | int8 weights | 29 (36.3%) | 63 (78.8%) | 48 (60.0%) | -2.50 (-6.25 to 0.00) | +0.005 (-0.004 to +0.015) |
| Llama-3.1-8B-Instruct | K16/V8 cache | 29 (36.3%) | 61 (76.3%) | 48 (60.0%) | 0.00 (-3.75 to +3.75) | +0.007 (-0.003 to +0.018) |
| Llama-3.1-8B-Instruct | both | 26 (32.5%) | 61 (76.3%) | 47 (58.8%) | -1.25 (-6.25 to +2.50) | +0.004 (-0.008 to +0.016) |

The table has the four records of the store page, with 80 questions that
have one right option. An accuracy cell gives the number of right answers.
The *interaction* is the cost of the bricks through the store minus their
cost on the whole record: `[m(bricks, store) - m(bricks, whole)] - [m(none,
store) - m(none, whole)]`. Here m is the accuracy in points, or the margin
of the right option over the best wrong option in nats. Each interval is a
95% bootstrap over the questions.

The rule was written before the runs: the store composes with a set of
bricks when the interval contains zero for both measures. Every interval in
the table contains zero. The store composes with int8 weights, with the
K16/V8 cache and with both, on both readers, within the resolution of 80
questions. With both bricks, the intervals exclude an interaction below
-2.50 points on Qwen3-8B and below -6.25 points on Llama-3.1-8B-Instruct.

Two checks hold on both readers with no brick. The whole record is 40 to 44
points above no record, and the store is 26 to 28 points above no record.
The store itself is 14 to 16 points below the whole record at this budget.
That cost belongs to the store. Within the resolution of the test, the
bricks do not change it.

The LM-head certificate was replayed on the hidden states of the scored
positions, 4,096 for each cell and memory. It returned the float32 argmax at
all 122,880 positions, and it read 50% of the head bytes.

The cells with bricks also read the store that the 16-bit reader wrote. With
both bricks, that interaction is +3.75 (0.00 to +8.75) points on Qwen3-8B
and -1.25 (-5.00 to +2.50) points on Llama-3.1-8B-Instruct. Of the 24
interaction intervals of the test, two exclude zero. Both belong to the
K16/V8 cell that reads the store of the 16-bit reader, on the margin. On
Llama-3.1-8B-Instruct the interaction is +0.008 nats, and the lower end of
its interval is 0.000002. On Qwen3-8B it is -0.022 (-0.040 to -0.005) nats.
The signs differ and both accuracy intervals contain zero. About one
interval in 20 excludes zero by chance.

One control belongs to the cells with the K16/V8 cache. In those cells the
reader attends through FP8 values when it scores the cells of the record and
when it reads, but the store of the tables is coded from the 16-bit values
of the prefill. A cache that holds FP8 values gives the coder FP8 values.
The control builds the store again from values rounded to FP8 and reads both
stores in one run. On Qwen3-8B, with the K16/V8 cache alone it answers 56 of
80 questions against 54 for the first store in the same run, and its
interaction is +5.00 (0.00 to +11.25) points; with both bricks it answers 54
of 80 questions against 54 for the first store in the same run, and its
interaction is +1.25 (-2.50 to +6.25) points. On Llama-3.1-8B-Instruct, with
the K16/V8 cache alone it answers 48 of 80 questions against 48 for the
first store in the same run, and its interaction is 0.00 (-3.75 to +3.75)
points; with both bricks it answers 47 of 80 questions against 47 for the
first store in the same run, and its interaction is -1.25 (-6.25 to +2.50)
points. Every interval of the difference between the two stores contains
zero, for accuracy and for the margin.

The control also reads again the memories of the first run, in a new
process. Llama-3.1-8B-Instruct ran on an RTX 4090 and Qwen3-8B on a Radeon
Pro W7900. The second run of Llama-3.1-8B-Instruct reproduces the first in
every number, in all 640 rows. The second run of Qwen3-8B does not, when a
record is in the cache: all 480 rows with a record differ, by 0.035 nats on
average in the log-probability of an option, and 1 to 5 of 80 answers change
in a memory. Its 160 rows with no record are identical. A probe finds the
source in the prefill of the record. Two prefills of one record in one
process give caches that differ in 35 of 36 layers, and reads through them
differ by 0.02 to 0.04 nats on average. Reads with no record repeat exactly,
and so do two reads of one cache. So on that GPU every prefill of a long
record is a little different, and the Qwen3-8B numbers of this section carry
that difference. The Llama numbers do not. The intervals include it, because
it is part of every row, but they cannot show an effect smaller than it.

A store needs no training, so the test is not limited to the four records
that have cartridges. The cell with no brick and the cell with both bricks
also read all 20 LongHealth records, 397 questions.

| Reader | Bricks | No record | Whole record | Store | Interaction, points | Interaction, nats |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | no brick | 150 (37.8%) | 309 (77.8%) | 264 (66.5%) |  |  |
| Qwen3-8B | both | 145 (36.5%) | 305 (76.8%) | 266 (67.0%) | +1.51 (-0.76 to +3.78) | -0.001 (-0.014 to +0.012) |
| Llama-3.1-8B-Instruct | no brick | 148 (37.3%) | 303 (76.3%) | 271 (68.3%) |  |  |
| Llama-3.1-8B-Instruct | both | 148 (37.3%) | 300 (75.6%) | 273 (68.8%) | +1.26 (-0.76 to +3.27) | +0.003 (-0.003 to +0.008) |

With both bricks, every interval of the interaction in this table contains
zero. The questions of one record share one store, so they are not
independent. A bootstrap over the 20 records allows for that. On Qwen3-8B it
gives -1.75 to +4.28 points and -0.016 to +0.014 nats. On
Llama-3.1-8B-Instruct it gives -1.26 to +4.01 points and -0.002 to +0.008
nats. These intervals contain zero too. The data exclude an interaction
below -1.75 points on Qwen3-8B and below -1.26 points on
Llama-3.1-8B-Instruct. Over the 20 records, the store with no brick is 11
points below the whole record on Qwen3-8B and 8 points below the whole
record on Llama-3.1-8B-Instruct.

The store that the 16-bit reader wrote is outside the rule. Read with both
bricks on the 20 records, its interaction is +2.52 (+0.50 to +4.53) points
on Qwen3-8B and +0.76 (-0.76 to +2.27) points on Llama-3.1-8B-Instruct. On
Qwen3-8B this interval excludes zero, and so does the one of the margin,
+0.015 (+0.006 to +0.026) nats. The direction is favourable: the bricks
change the accuracy by -1.01 points on the whole record and by +1.51 points
through that store. The cause is not established, and the other reader does
not show it.

Prefix integrity is a separate question from accuracy. A stored KV object
must stay deterministic, reloadable, position-compatible and correctly
identified for every request that reuses it ([prefix integrity
analysis](prefix-integrity-analysis.html)).
[`scripts/fdec_store_pia.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_store_pia.py)
gives the positions that real builds keep to the harness of that analysis.
Its unit is a cell, one layer and head of one token, and a block of 16
tokens is whole only when it has all its cells. For Qwen3-8B on the Radeon
Pro W7900, three builds of one record from the same prefix and the same
configuration are three different objects. Two builds differ in 0.9% to 1.1%
of their scored cells, in about half of the heads. The harness returns
`DANGEROUS_FOR_PREFIX_SHARING` for them, with and without the bricks,
because one prefix gives more than one artifact. The cause is the arithmetic
of that GPU, as for the reads above, and not the method: on a CPU with a
small reader, a rebuild gives identical bytes. One of the three builds saw
other questions. It differs from a rebuild by no more than two rebuilds
differ, and on the CPU it gives the same bytes, so the selection does not
depend on the query.

One build alone, found by the digest of its own payload and not by its
prefix, is `SAFE_ONLY_WITH_CUSTOM_CONNECTOR`. Of its 628 blocks, 3 are
whole, the template rows, and 625 are partial: the store keeps a different
set of positions in each head, so an ordinary block-hash prefix cache cannot
reuse it. The store tool writes the identity that this class needs. Its
manifest holds the digest and the length of the source prefix, a marker that
the selection reads no query, the selector, the coder, a digest of the code,
the reader with its bricks and a digest of the payload, and a second file
holds the positions that each layer and head keeps. The store file does not
hold those positions: they are implicit in the rotation of the kept keys. A
read refuses a store of another prefix, another payload or another reader.
The stores of the tables were built before the manifest existed. On the CPU,
reads in another order give identical numbers and leave the stored tensors
unchanged. Three parts are open: the same check of rebuilds on the RTX 4090,
a read in a real serving engine, and the drift. At this budget the store
changes the answer of the reader on 19% to 35% of the questions against the
whole record, which is large for a shared cache object.

The store stays a candidate brick. The test covers one benchmark, one byte
budget and one selector, and the read has no thinking. On the GPU that built
it for Qwen3-8B, it does not pass the prefix integrity analysis as an object
that is found by its prefix. Found by its own digest, it needs a custom
connector.

## What the measurements corrected

Each stricter measurement found an error in an earlier result. Both
corrections are recorded here, because they are the reason for the rules of
the method.

### A published byte saving was in-sample

The first held-out run of the matrix found that the certified LM-head
decode, as first published, saved no bytes. The certificate bounds every
logit with a low-rank shadow of the head plus a residual term for the part
of the hidden state outside the shadow basis. The earlier replay built a
rank-1280 basis from the same 600 to 1,500 hidden states it then scored. A
basis fitted to so few states contains them, the residual was near zero,
and the certificate read about a quarter of the head. With the basis built
from 65,408 train positions and scored on 8,176 test positions, the same
certificate opened every vocabulary block and read 118% of the dense head.

The token was exact in both cases. Only the byte count was wrong, and only
a held-out measurement could show it. A rank sweep then found that the
saving returns near full rank, where the method becomes an int8 screen of
the whole head followed by an exact fetch of 1% to 6% of the rows. That
configuration reads 51% to 56% of the head on unseen text, and it is the
one the matrix now uses. The [certified decode page](lm-head-decode.md)
carries the full sweep.

This is the reason for the rule that a brick counts only after the matrix
has measured it held-out and in combination.

### The first matrix rounded attention scores to 16 bits

The first version of the matrix gave the 16-bit Qwen2.5-7B model a
perplexity of 9.84. The correct value is 8.44. The task-accuracy run
exposed the error: the same 16-bit model solved only 18% of the GSM8K
problems.

The harness replaces the attention function of the model, because the
asymmetric cache changes how values are read. For the unmodified model it
called the plain attention function of the transformers library. That
function rounds the query-key scores to the model data type before the
softmax. bfloat16 keeps 8 significant bits, so a score near 700 moves in
steps of 4. Qwen2.5-7B has a mean absolute score of 713 in its last layer,
and the rounding moves a score there by 1.4 on average. A fused attention
kernel accumulates the scores in float32 and does not have this error. The
fused kernel is the default path of the library and of a serving engine.

| attention arithmetic, 16-bit Qwen2.5-7B | perplexity | GSM8K problems solved, of 32 |
|---|---:|---:|
| fused kernel, the library default | 7.462 | 24 |
| plain function, scores rounded to 16 bits | 8.843 | 7 |
| float32 scores and value sum, 16-bit output | 7.463 | 25 |

The perplexity is on WikiText-2 test, 8 sequences of 512 tokens, and the
problems are the first 32 of the GSM8K test set, on one RTX 4090. The same
check on one Radeon Pro W7900 gives 7.459, 8.801 and 7.459, and 25, 7 and
25 problems.
Llama-3.2-3B and Qwen3-8B have attention scores below 50, and the three
paths agree within 0.03 in perplexity on both.

Every cell now computes attention with float32 scores and a float32 value
sum, the 16-bit model included. The asymmetric cache cell therefore differs
from its reference only in the precision of the values.

All three models were measured again. Llama-3.2-3B and Qwen3-8B moved by
less than 0.03 in perplexity. Qwen2.5-7B changed in two ways. Its 16-bit
perplexity is 8.44 and not 9.84. And it is no longer the weakest model: the
first matrix showed int8 weights changing 8.3% of its predicted tokens, and
with correct attention they change 2.4%, close to the 1.7% and 2.0% of the
other two models. With scores rounded to 16 bits, a small change to the
model moves many scores across a rounding step, which is the likely source
of the 8.3%.
[`scripts/fdec_attn_precision.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_attn_precision.py)
runs this check on any model.

## Speed so far

The matrix shows that the bricks agree in what they compute. Speed needs
each brick in a real kernel, and two measurements exist.

Two byte reducers have run together in one serving engine. Packed int4
weights and the asymmetric cache, with 16-bit keys and FP8 values, ran in
one vLLM and FlashInfer process on Qwen3-8B, with
8,192 input tokens at batch 32 on one H100. Request throughput was 3.45%
higher than the same weights with a 16-bit cache, against 3.55% with dense
weights, so the cache brick keeps its gain when the weights are packed
([asymmetric KV results](asymmetric-results.html#throughput)). That
workload is mostly prefill and its weights are int4, so it does not test
the decode byte model here.

The certified head has Triton kernels but is not in a serving engine. On
hidden states it has not seen it runs at 0.99 to 1.28 times the speed of
the dense head in the mean, and on three of the four models its
95th-percentile token takes about 1.8 times as long.
[`scripts/fdec_cert_latency.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_cert_latency.py)
builds the full-rank shadow from WikiText-2 train hidden states and times
1,000 WikiText-2 test positions, one token at a time, against the dense
16-bit head on the same GPU.

| model | GPU | dense head, mean | certified head, mean | speed, mean | speed, median | p95, dense → certified | certified | head read |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | RTX 4090 | 1.166 ms | 1.087 ms | 1.07× | 1.23× | 1.17 → 2.11 ms | 88.0% | 73.1% |
| Llama-3.2-3B | RTX 4090 | 0.867 ms | 0.678 ms | 1.28× | 1.30× | 0.87 → 0.67 ms | 98.6% | 57.6% |
| Qwen3-8B | Radeon Pro W7900 | 2.002 ms | 1.978 ms | 1.01× | 1.16× | 2.01 → 3.68 ms | 87.5% | 73.5% |
| Qwen2.5-0.5B | RTX 4090 | 0.311 ms | 0.315 ms | 0.99× | 1.04× | 0.31 → 0.58 ms | 95.0% | 67.1% |

The timed variant makes one fused fetch of the vocabulary blocks with the
highest bounds and checks the certificate once. A token that does not
certify falls back to the dense head, and "head read" counts the whole head
for it. The variant that reads the fewest bytes is not the fastest: opening
one block at a time reads 51% to 56% of the head, the figure in the matrix,
but runs at 0.72 to 1.16 times the dense head because each block costs a
kernel launch. A dense head at batch 1 takes 0.3 to 2 ms, so there is
little time to win.

The earlier figures of 1.97 and 1.85 times came from the in-sample shadow.
The same in-sample setup on these GPUs gives 1.56 to 1.78 times on the
three larger models, so most of the difference comes from the shadow and
not from the kernel.
The [certified decode page](lm-head-decode.md#latency-on-held-out-hidden-states)
has the details.

## Running it

```
make defconfig-fdec
make
```

`defconfig-fdec` selects Qwen2.5-7B and Llama-3.2-3B with all three dense
bricks. Qwen3-8B, the third model of the tables, was measured on a 48 GiB
GPU and is not in the default; add it to `CONFIG_FDEC_MODELS`. `make` runs [`scripts/fdec_compose.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_compose.py)
once per model, writes one JSON result per model and a `REPORT.md` table
under `results/fdec`, and exits non-zero if any cell fails to compose. The
report gives the interaction term of each model with its 95% interval. A
model with a result file is skipped, so an interrupted run resumes. The
7B model needs a GPU with 24 GiB; each model takes two to five minutes.

`make defconfig-fdec-smoke && make` runs the same eight cells on
Qwen2.5-0.5B on the CPU in under three minutes. It checks the harness, not
the numbers: its calibration set is small.

`make fdec-tasks` adds the task check. It runs
[`scripts/fdec_task_acc.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_task_acc.py)
once per model: GSM8K and MMLU for the 16-bit model, each enabled brick
alone and the stack, on the same items. It is not part of the default
target, because it takes about four hours for the 3B model on one RTX 4090.
`make fdec-report` then adds the task tables to `REPORT.md` and fails if a
cell is significantly below the 16-bit model. The test is the exact McNemar
test on the items that changed, with a Bonferroni correction over the cells
of one model and task, at 0.05. When a cell differs from the 16-bit model
on the test split, you can check it on other problems:
`scripts/fdec_task_acc.py --gsm-split train` scores the 7,465 GSM8K
training problems that are not prompt examples.

The options live in [`Kconfig.fdec`](https://github.com/mcgrof/knlp/blob/main/Kconfig.fdec). `CONFIG_FDEC_MODELS`
takes a space-separated list of Hugging Face model ids. Each brick has its
own switch, and the harness measures every subset of the enabled bricks.

Two more tools cover what the matrix does not.
[`scripts/fdec_cert_heldout.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_cert_heldout.py) sweeps the
certificate rank on held-out hidden states. The cartridge cells use
[`cas_cart_loss.py`](https://github.com/mcgrof/knlp/blob/main/research/cartridges_cas/scripts/cas_cart_loss.py)
with `W8=1` for the int8 reader and
[`cas_cart_quantize.py`](https://github.com/mcgrof/knlp/blob/main/research/cartridges_cas/scripts/cas_cart_quantize.py)
with `SCALE=none` for the stored cartridge; they need a trained cartridge
and its self-study conversations.
[`scripts/fdec_cart_cells.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_cart_cells.py)
turns the two result files of a document into the cell table with its
intervals.

The store cells use
[`scripts/fdec_store_cells.py`](https://github.com/mcgrof/knlp/blob/main/scripts/fdec_store_cells.py).
Its `cut` command builds the stores of one cell with the reader of that
cell. `read` asks the questions through no record, the whole record and
each store, and replays the certificate on the scored positions. `report`
prints the cells and the interaction terms with their intervals. The tool
needs the LongHealth `benchmark_v5.json` file. With `--data-sha256` it
refuses a file with another hash; the runs on this page read
`82d34d9da47ab279d7aa89a6bdf298c0ac79f1e506e1dd0a3ea69a1ad5e2cb45`.
A cell of four records takes about five minutes for an 8B reader on one
RTX 4090.

## Adding a brick

A new brick enters the stack in four steps. State the byte pool it attacks
and its solo result on a held-out evaluation. Add it to
`scripts/fdec_compose.py` as either a transform that changes the model or
its attention, or a measurement that checks an exactness claim on the
perturbed model. Add its factor to the byte model. Then run the matrix: the
brick is in when every cell that contains it composes on at least two model
families.

A brick that needs calibration must take it from the train split. A brick
with an exactness claim must have that claim checked in every cell, not
only alone.

## Limits and open cells

The matrix measures quality and bytes with the bricks emulated in PyTorch:
weights are rounded in place, values pass through a direct FP8 cast,
attention runs with float32 arithmetic, and the certificate is replayed
against float32 logits. It shows that the bricks do not conflict in what
they compute. It does not measure speed.

The bytes-saved column is a model of bytes read, not a latency. Turning it
into latency needs each brick in a real kernel in one serving stack. The
asymmetric KV cache has that today in the modified vLLM and FlashInfer
branches described in [decode reproduction](decode-reproduction.md). No
serving engine runs all the bricks together, and no measurement yet
compares the decode latency of the full stack with the byte model.

The perplexity evaluation is WikiText-2 only. The weight study also used a
cross-domain calibration check; the matrix does not yet repeat it. The
task tables and their six control runs are complete. The controls on other
GSM8K problems use training problems, which the models may have seen. The
two GSM8K gains of Qwen3-8B belong to the arithmetic of one run: they are
not reproduced on other problems or on a second GPU. A smaller gain on the
test problems is not excluded.

Linear-attention models are not in the matrix. The cartridge cells cover
one model and two documents. The store cells cover two readers on one
benchmark, with one byte budget and one selector, and their read has no
thinking. The store does not yet pass the prefix integrity analysis: its
builds on one GPU are not deterministic, and it needs a custom connector.
