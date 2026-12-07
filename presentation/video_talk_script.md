# Final talk script: Top-k Self-Conditioning for DiffusionGemma

21 slides, about 1,600 spoken words (about 11.5 minutes). **Bold** marks the numbers to say clearly. Slide 4 builds on click.

---

## Slide 1: Title (0:15)

Hi everyone. Today I'll talk about our project, Top-k Self-Conditioning for DiffusionGemma. Our aim is to make a diffusion language model's sampler cheaper inside a real serving engine, without changing its answers. I'm Shreenidhi, and my teammates are Shreya and Vanshika.

## Slide 2: Why serving cost matters (0:40)

All of us use LLMs today: for coding, for productivity, for the tasks we find boring. And how many times have we seen "server busy" or "you've been rate limited", usually right when we need it most?

These limits exist because every answer needs GPU compute, and GPUs are expensive. So what a provider really optimizes is throughput: how many tokens one GPU can serve per second. More tokens per GPU means more users, at the same cost.

## Slide 3: Sequential decoding limits parallelism (0:45)

This is also why research is moving towards diffusion language models. Autoregressive models write one token per full pass: a 500-token answer needs 500 passes in a row. Diffusion models refine a whole block of tokens in parallel over about 12 steps; DiffusionGemma commits around **20 tokens per pass**, so one user gets an answer much faster.

But parallel decoding shifts the bottleneck. Every step now scores **67 million** logits per request, and the paper measured sampling at **3 of 12.6 milliseconds, about 24%** of a step. And at about **32 concurrent requests**, autoregressive Gemma with speculative decoding overtakes it in throughput.

## Slide 4: DiffusionGemma architecture: where we intervene (1:00)

(Click 1) DiffusionGemma reads the prompt once with a causal encoder and stores it in a KV cache.

(Click 2) At every denoising step, a bidirectional decoder looks at all 256 positions of the canvas, and the LM head gives each position a score for every one of **262,144** vocabulary tokens.

(Click 3) Then the sampler. For each position it computes the entropy: low entropy means almost all the probability is on one token, so the model is confident, and those positions get committed. It also builds the self-conditioning hint, which DiffusionGemma feeds into the next step: a probability-weighted average of all 262,144 token embeddings.

(Click 4) The paper measured this sampling at about **a quarter of each step**, and said top-k should help at larger batches, but never tested it. That is what we set out to do.

## Slide 5: Experiments (0:10)

Now our experiments: first the data, then the real tail distribution, why we chose 64, how we certify decisions, our Hugging Face prototype, and finally vLLM.

## Slide 6: Data (0:30)

We use two benchmarks from the DiffusionGemma report, with no training. GSM8K is grade-school math with short answers: it checks that cheaper decisions are still correct. We use all **1,319** test questions. GPQA-Diamond is graduate-level science with long answers: it checks that the model still knows when to stop. We use **198 questions, three times each**.

## Slide 7: Why retain only 64 candidates? (0:35)

For top-k to work, what we discard must not matter. On DiffusionGemma's real distributions for math, code and chat, the top 64 tokens hold **more than 97%** of the probability, and a sample lands outside them only **0.04 to 0.4%** of the time.

## Slide 8: Why 64? Near the error floor; smaller k saves little (0:40)

Why 64? We swept k on real logits. On the left: the average row's hint error is already at its floor by **64**, and the worst rows reach the rounding floor at 128. Why not 128, then? It would cut the worst-row error from **0.8% to 0.3%**, but the sampler gets twice as slow and we lose almost half the speed gain, while at 64 the answers already match stock. Smaller k is risky: at **k = 16**, one row in a hundred has **more than 21%** of its probability outside the top 16. On the right is the trade-off: going from 64 down to 16 could save under **2 points** of step time, 10.1 to 11.9%, while the worst-case tail grows from **1% to 21%**. Going above 64 loses most of the speed for almost no quality. So 64 is the knee of the curve.

## Slide 9: Certify decisions using entropy bounds (0:45)

Even a small tail could sometimes matter, so we made the decisions certified. We know the top 64 and the total tail mass, but not how the tail is spread. The entropy is lowest if the whole tail sits on one token, and highest if it is spread evenly. If both bounds fall on the same side of the commit threshold, the decision is provably the same as the full sampler. If they straddle it, that position uses the full computation, which in the full pipeline happened for **under 1%** of positions.

## Slide 10: Start with a Hugging Face prototype (0:45)

We started in the Hugging Face pipeline, because its code is readable and easy to change. Certified decisions matched the full sampler, **zero mismatches in 400**, and GSM8K accuracy stayed at **98%**. Without self-conditioning it dropped to **78%**, so the hint must be kept, just made cheaper. But the chart shows Hugging Face's own sampler is about **4 to 5 times slower** than vLLM's. Beating a slow baseline proves nothing, so we moved to vLLM.

## Slide 11: Experimental setup (0:35)

We had A100s, so we used the **FP8** version of the **26-billion**-parameter model: its weights are stored as 8-bit numbers, so it fits on one GPU, with no GPU-to-GPU traffic hiding the sampler. We used vLLM, with thinking mode off and answers capped at **2,048** tokens to fit our budget. Stock in this setup: **95.8%** on GSM8K, **65%** on GPQA, about **780 tokens per second**.

## Slide 12: Where the optimization opportunity remained (0:25)

Where is the gap in vLLM? Compared with the Hugging Face path, vLLM already fuses argmax, entropy and sampling into one pass. What still runs over the whole vocabulary is the softmax write and the dense self-conditioning hint. That is the remaining bottleneck.

## Slide 13: The dense hint becomes the largest timed component (0:35)

Measured, the hint is about **two thirds** of the sampler, **116 milliseconds** at batch 64, and it grows with the batch. That is our main target.

## Slide 14: Self-conditioning: dense to top-k (0:30)

Stock vLLM multiplies all 262,144 probabilities by the entire embedding table. We use only the top 64: 64 weights times 64 embedding rows, with the tail as its average embedding. That reads about **4,000 times** fewer rows.

## Slide 15: Fuse work instead of adding extra passes (0:45)

Against vLLM's sampler at batch 16: adding top-k alone gave only **1.13 times**, because finding the top 64 meant reading all the logits a second time. So we fused it: one read gives the statistics and a running list of the top 64, **2.3 times** faster. The chart shows the gap growing with batch size: at batch 64, with exact top-k sampling, the sampler goes from **196 to 36 milliseconds**, **5.5 times** faster, and its extra memory drops from **8.2 to 0.2 GB**.

## Slide 16: Sample from the complete distribution (0:45)

Why was sampling so expensive? To draw a token from the softmax in a single pass, vLLM uses the Gumbel trick: it adds random noise to every one of the 262,144 scores and takes the largest. That is an exact sample, but it costs a random number and two logarithms per vocabulary entry. We already have the top 64 and the tail mass, so we sample directly: with probability one minus the tail, pick within the top 64; otherwise draw from the rest. Same distribution, a few random numbers.

## Slide 17: Sampler speed-up increases with load (0:45)

Inside a running vLLM server with real GSM8K traffic, after fixing how vLLM batches the sampler, our sampler is **1.9 times** faster at 4 concurrent requests and **2.9 times** at 16. Stock's sampler cost per request grows **27%** with load; ours stays flat at about **1.1 to 1.5 milliseconds**. The profiler shows only the parts we changed got faster.

## Slide 18: End to end, throughput rises 6–8% (0:35)

End to end, our final tail-kept hint raises throughput **6.4% at 8** and **8.3% at 16** concurrent requests, and every configuration matches what the sampler's speed-up and share predict. The sampler is about 16% of a step, so the ceiling is about **18%**.

## Slide 19: Quality: the hint matters, even when approximate (0:45)

On GSM8K, stock gets **95.8%** and ours **96.1% and 95.5%**, within noise. GPQA exposed a problem. Look at one position where the top 64 hold 90%: our first hint gave the tail's 10% to the top 64, making the model look over-confident, and **28** long answers failed to stop. Keeping the top 64 at their true weights and the tail as its average fixed it: **65.3%**, the same as stock's **65.0%**.

## Slide 20: How this compares with the paper (0:25)

The paper predicted top-k would help at larger batches but never tested it. We tested it: the gain is real, it grows with load, and it is bounded by the sampler's share. Our GPQA is below the paper's because we ran without thinking mode, for stock and ours alike.

## Slide 21: A production-oriented path to efficient diffusion (0:35)

To conclude: the top 64 tokens are enough to keep the full sampler's decisions. Our fused kernel is **5.5 times** faster than vLLM's sampler alone and **2.9 times** faster in real serving, raising throughput **6 to 8%** with the same answers. We also found and fixed a deadlock in vLLM. Next, we want to use the diffusion model as a fast drafter for an autoregressive model that verifies its tokens, where a cheap sampler matters even more; we also want a gain at batch size 1, to measure the autoregressive crossover, and to upstream our fixes. Thank you.
