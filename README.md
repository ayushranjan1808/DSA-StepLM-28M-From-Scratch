Markdown# DSA-StepLM-28M: Building & Pre-Training an Algorithmic Reasoning LLM From Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayushranjan1808/DSA-StepLM-28M-From-Scratch/blob/main/DSA_StepLM_28M_From_Scratch.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DSA--StepLM--28M-yellow)](https://huggingface.co/Ayush1029384756/DSA-StepLM-28M)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pure%20From%20Scratch-ee4c2c)](https://pytorch.org/)

> **"Fine-tuning teaches an existing model a new accent; Pre-training from scratch builds the brain itself."**

**DSA-StepLM-28M** is a **27.80 Million parameter** Llama-style Causal Transformer built and trained **from random initialization (zero pre-trained weights)** in pure PyTorch. Given any Data Structures & Algorithms (DSA) problem and input, it generates a **complete, step-by-step execution dry-run** (tracking pointers, swaps, stack/queue states, and DP tables) followed by **Time and Space Big-O complexity**.

This guide is written as a **step-by-step engineering walkthrough** so that anyone—even someone building their very first Language Model—can read through and understand every concept, every technical term, and every design decision behind this project.

---

## Table of Contents
1. [What Does "From Scratch" Mean? (Pre-Training vs. Fine-Tuning)](#1-what-does-from-scratch-mean-pre-training-vs-fine-tuning)
2. [Step 1: Designing the Synthetic Execution-Trace Dataset](#2-step-1-designing-the-synthetic-execution-trace-dataset)
3. [Step 2: Training a Custom Byte-Level BPE Tokenizer](#3-step-2-training-a-custom-byte-level-bpe-tokenizer)
4. [Step 3: Building the Llama-Style Causal Transformer Architecture](#4-step-3-building-the-llama-style-causal-transformer-architecture)
5. [Step 4: The Pre-Training Loop (Teaching the Random Brain to Think)](#5-step-4-the-pre-training-loop-teaching-the-random-brain-to-think)
6. [Step 5: Scaling to 20 Algorithms & Solving Modulo Math with Scratchpads](#6-step-5-scaling-to-20-algorithms--solving-modulo-math-with-scratchpads)
7. [Step 6: Unseen Multi-Algorithm Benchmark (90.0% / 18 of 20)](#7-step-6-unseen-multi-algorithm-benchmark-900--18-of-20)
8. [Quick Inference Code (Run Locally or on Colab)](#8-quick-inference-code-run-locally-or-on-colab)

---

## 1. What Does "From Scratch" Mean? (Pre-Training vs. Fine-Tuning)

Most AI projects take an existing open-source model (like Llama-3 or Gemma) that already knows English and code, and adjust its weights slightly—that is **Fine-Tuning**.

In **DSA-StepLM-28M**, we did **Pre-Training From Scratch**:
* At **Step 0**, every single one of the **27,795,968 parameters** inside the neural network was filled with **pure random numbers**.
* The model did not know what an array (`[]`), a number (`42`), an equals sign (`=`), or an algorithm (`Binary Search`) was. When prompted at Step 0, it literally output gibberish: `oooooooooooooooooooo='))}['...`
* Every piece of logic, syntax, pointer movement, and Big-O complexity was learned solely from our dataset and PyTorch training loop.

---

## 2. Step 1: Designing the Synthetic Execution-Trace Dataset

### Why Execution Traces Instead of Just Answers?
If you train a model only on `Input: [4, 11, 19, 24, 31], Target: 31 -> Output: 4`, the model tries to guess the answer in one giant leap and frequently hallucinates. Instead, we formatted every example as a **structured dry-run trace** wrapped between special control tokens (`<|bos|>` for *Beginning of Sequence* and `<|eos|>` for *End of Sequence*):

```text

ALGO: Binary Search
INPUT: arr=[5, 12, 19, 24, 31, 45], target=31
TRACE:
Step 1: low=0, high=5 -> mid=2, arr[2]=19 < 31 -> low=3
Step 2: low=3, high=5 -> mid=4, arr[4]=31 == 31 -> FOUND at index 4
OUTPUT: index=4
COMPLEXITY: Time=O(log n), Space=O(1)


Key Data Engineering Concepts Used
Deterministic Programmatic Generation: We wrote Python simulators for 20 core DSA algorithms that execute each algorithm on randomized inputs and record every intermediate variable change. Because Python computes the ground truth, the dataset has zero human labeling errors.

Train / Validation Split (95% / 5%): Out of 189,000 generated traces, 95% were placed in train.txt (used to update model weights) and 5% in val.txt (held back as an unseen exam paper to check whether the model is genuinely learning logic or just memorizing).

Memory-Mapped Binary Packing (uint16): Loading millions of text lines into Python lists consumes massive RAM. Instead, we converted all text into token IDs and saved them as flat binary files (train.bin and val.bin) using numpy.memmap with uint16 (unsigned 16-bit integers, capable of storing token IDs from 0 to 65,535). This allows the GPU to stream random 512-token slices straight from disk with nearly zero RAM overhead.



3. Step 2: Training a Custom Byte-Level BPE Tokenizer
What Is a Tokenizer?
Neural networks cannot read raw English letters or symbols; they only process numbers. A Tokenizer is a translator that converts text into a sequence of integer IDs (and decodes output IDs back into readable text).



Why Train Our Own Custom Tokenizer?
General LLMs use huge vocabularies (50,000 to 128,000 tokens) filled with words like "photosynthesis" or "Shakespeare". For a compact 28M parameter model, a massive vocabulary wastes millions of parameters on unused words. Instead, we trained a domain-specific Byte-Level BPE (Byte-Pair Encoding) tokenizer from scratch with vocab_size = 4,096:

How BPE Works: It starts with the 256 basic ASCII/UTF-8 bytes and repeatedly merges the most frequent adjacent character pairs into single tokens. For example, common algorithmic patterns like Step , low=, high=, mid=, -> , and O(log n) each become a single compact token ID.

Byte-Level Fallback: Because the base alphabet operates at the byte level, unseen text can be broken down into individual UTF-8 bytes rather than failing completely.

Special Tokens: We reserved 4 special control tokens (<|pad|>, <|bos|>, <|eos|>, <|unk|>) so the model knows exactly where a trace starts and where to stop generating.



4. Step 3: Building the Llama-Style Causal Transformer Architecture
Rather than using an older GPT-2 architecture, we implemented a modern Llama-style Decoder-Only Causal Transformer (DSAStepLM) in pure PyTorch (model.py).

Glossary of Every Architectural Component

Causal Self-Attention->	The core mechanism that lets each token look backward at previous tokens to decide what comes next (e.g., looking back at arr=[5, 12, 19] to know what arr[2] equals). "Causal" masking hides future tokens during training so the model cannot cheat by peeking ahead.


Multi-Head Attention (8 heads)->	Instead of one attention mechanism, we split the 512-dimensional representation into 8 parallel heads (64 dims each). One head can track array indices (mid=2), another tracks values (19), and another tracks comparisons (< 31).


RoPE (Rotary Position Embeddings)->	Standard Transformers don't inherently know token order. RoPE rotates Query and Key vectors by an angle proportional to their position, encoding relative distance between tokens—essential for tracking array indices accurately.


RMSNorm (Root Mean Square Norm)->	A faster, simpler normalization layer than LayerNorm. It rescales activation magnitudes before every attention and MLP block so gradients neither explode to infinity nor vanish to zero.


SwiGLU MLP (Feed-Forward Network)->	After attention gathers context, the MLP processes that information. SwiGLU uses a gated activation (SiLU(xW1) * xW2) with hidden_dim = 1,376, giving the network stronger non-linear reasoning than standard ReLU.


Weight Tying->	The input Token Embedding table (4096 × 512) and the final Output LM Head (512 × 4096) share the exact same weight matrix. This saves ~2.1 million parameters and speeds up convergence.



Exact Parameter Breakdown
Layers (n_layer): 8 Transformer blocks

Embedding Dimension (d_model): 512

Attention Heads (n_head): 8 (head_dim = 64)

Context Window (block_size): 512 tokens

Total Trainable Parameters: 27,795,968 (~27.80 Million)



5. Step 4: The Pre-Training Loop (Teaching the Random Brain to Think)
How Next-Token Prediction Works

During training, we sample a batch of 32 random sequences, each 512 tokens long (32 × 512 = 16,384 tokens per step). For every position $t$, the model predicts token $t+1$:Input: ALGO: Binary $\rightarrow$ Target: SearchInput: ALGO: Binary Search $\rightarrow$ Target: INPUT:


Key Training Concepts Explained
1. Cross-Entropy Loss: Measures how surprised the model is by the true next token. At Step 0 (uniform random guessing across 4,096 tokens), the theoretical loss is $\ln(4096) \approx 8.317$. Our initialized model measured 8.3755, confirming clean initialization. As the model learns algorithmic logic, loss drops toward 0.12.


2.AdamW Optimizer (weight_decay = 0.1): An adaptive optimizer that maintains per-parameter momentum and variance while decoupling weight decay to prevent overfitting.


3.Linear Warmup + Cosine Learning Rate Decay: Starting with a large learning rate on random weights destabilizes gradients. We linearly warmed up the learning rate from 0 to 6e-4 over the first 200 steps, then smoothly decayed it along a cosine curve down to 6e-5 so the model could settle into a sharp minimum.


4.Mixed Precision (fp16) & Gradient Clipping (max_norm = 1.0): Running matrix multiplications in 16-bit floating point (torch.amp.autocast) roughly doubled training speed on an NVIDIA Tesla T4 GPU, while clipping gradient norms prevented sudden numerical spikes.



## 6. Step 5: Scaling to 20 Algorithms & Solving Modulo Math with Scratchpads

We trained **DSA-StepLM-28M** across three progressive curriculum stages:

| Stage | Algorithms Covered | Dataset Size | Training Steps | Best Val Loss | Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1 (V1)** | 8 Core Algorithms | 120,000 traces | 4,500 | `0.1685` | Learned structured execution traces from scratch (`87.5%` unseen accuracy). |
| **Stage 2 (V2)** | 16 Algorithms (+Selection/Insertion Sort, BFS, DFS, Knapsack, Sieve, Binary Exp, Palindrome) | 160,000 traces | 3,500 | `0.1315` | Replay of old 8 algorithms prevented *Catastrophic Forgetting*; achieved **`93.8%` (15/16)** accuracy. |
| **Stage 3 (V3)** | 20 Algorithms (+Merge Sort, Quick Sort, Dijkstra, Coin Change + **Scratchpad GCD**) | 189,000 traces | 2,500 | **`0.1233`** | Fixed modulo arithmetic errors; achieved **`90.0%` (18/20)** accuracy across 20 algorithms. |

### Case Study: Fixing Modulo Arithmetic via Chain-of-Thought Scratchpads
In Stages 1 and 2, the model achieved nearly 100% accuracy on state-tracking algorithms, yet repeatedly slipped on **Euclidean GCD** modulo steps (for example, predicting `96 % 36 = 26` instead of `24`).

* **Why It Happened:** Computing `96 % 36` in a single token step forces an 8-layer Transformer to perform division ($96 \div 36 = 2$), multiplication ($36 \times 2 = 72$), and subtraction ($96 - 72 = 24$) simultaneously inside one forward pass.
* **The Scratchpad Solution:** Inspired by *Chain-of-Thought* and *Scratchpad Arithmetic* research, we decomposed each GCD step into explicit intermediate arithmetic tokens:
  * **Before (Single-Jump):** `Step 1: 96 % 36 = 24 -> (a=36, b=24)`
  * **After (Scratchpad):** `Step 1: 96 = 36 * 2 + 24 (diff 96-72=24) -> rem=24 -> (a=36, b=24)`
* **Result:** In Stage 3, the model generalized to unseen Euclidean GCD inputs (`a=84, b=30 -> gcd=6`) with exact step-by-step arithmetic.

---
Case Study: Fixing Modulo Arithmetic via Chain-of-Thought Scratchpads
In Stages 1 and 2, the model achieved nearly 100% accuracy on state-tracking algorithms, yet repeatedly slipped on Euclidean GCD modulo steps (for example, predicting 96 % 36 = 26 instead of 24).

Why It Happened: Computing 96 % 36 in a single token step forces an 8-layer Transformer to perform division ($96 \div 36 = 2$), multiplication ($36 \times 2 = 72$), and subtraction ($96 - 72 = 24$) simultaneously inside one forward pass.


The Scratchpad Solution: Inspired by Chain-of-Thought and Scratchpad Arithmetic research, we decomposed each GCD step into explicit intermediate arithmetic tokens:
     .)Before (Single-Jump): Step 1: 96 % 36 = 24 -> (a=36, b=24)
     .)After (Scratchpad): Step 1: 96 = 36 * 2 + 24 (diff 96-72=24) -> rem=24 -> (a=36, b=24)

Result: In Stage 3, the model immediately generalized to unseen Euclidean GCD inputs (a=84, b=30 -> gcd=6) with exact step-by-step arithmetic.

## 7. Step 6: Unseen Multi-Algorithm Benchmark (`90.0%` / `18 of 20`)

Evaluated greedily (`temperature = 0.05`) on 20 unseen algorithmic inputs:

| # | Algorithm | Unseen Test Input | Expected Output | Status |
| :---: | :--- | :--- | :--- | :---: |
| 01 | Binary Search | `arr=[3, 9, 15, 22, 34, 49, 61], target=34` | `index=4` | PASS |
| 02 | Two Pointers Pair Sum | `arr=[3, 8, 14, 21, 29, 40], target=37` | `pair=(1, 4)` | PASS |
| 03 | Kadane Max Subarray | `arr=[-4, 7, -2, 9, -11, 6, 8]` | `max_sum=17` | PASS |
| 04 | Bubble Sort | `arr=[29, 10, 14, 37, 13]` | `sorted=[10, 13, 14, 29, 37]` | PASS |
| 05 | Fixed Sliding Window | `arr=[4, 9, 2, 11, 6, 8, 3], k=3` | `max_window_sum=25` | PASS |
| 06 | DP Climbing Stairs | `n=7` | `ways=21` | PASS |
| 07 | Euclidean GCD (Scratchpad) | `a=84, b=30` | `gcd=6` | PASS |
| 08 | Stack Valid Parentheses | `s='{[()]}'` | `is_valid=True` | PASS |
| 09 | Selection Sort | `arr=[31, 12, 25, 8, 19]` | `sorted=[8, 12, 19, 25, 31]` | PASS |
| 10 | Insertion Sort | `arr=[22, 7, 15, 3, 18]` | `sorted=[3, 7, 15, 18, 22]` | PASS |
| 11 | BFS Graph Traversal | `adj={0:[1,2], 1:[0,3], 2:[0,4], 3:[1], 4:[2]}, start=0` | `order=[0, 1, 2, 3, 4]` | PASS |
| 12 | DFS Graph Traversal | `adj={0:[1,2], 1:[0,3], 2:[0,4], 3:[1], 4:[2]}, start=0` | `order=[0, 1, 3, 2, 4]` | PASS |
| 13 | 0/1 Knapsack DP | `weights=[2, 3, 4], values=[10, 15, 20], capacity=5` | `max_value=25` | PASS |
| 14 | Sieve of Eratosthenes | `n=18` | `primes=[2, 3, 5, 7, 11, 13, 17]` | PASS |
| 15 | Binary Exponentiation | `base=3, exp=5, mod=100` | `ans=43` | PASS |
| 16 | Two Pointer Palindrome | `s='racecar'` | `is_palindrome=True` | PASS |
| 17 | Merge Sort | `arr=[38, 27, 43, 3, 9]` | `sorted=[3, 9, 27, 38, 43]` | PASS |
| 18 | Quick Sort | `arr=[19, 7, 15, 12, 16]` | `sorted=[7, 12, 15, 16, 19]` | Character OOV (`Q` in V1 vocab) |
| 19 | Dijkstra Shortest Path | `adj={0:[(1,4),(2,1)], ...}, src=0` | `dist=[0, 3, 1, 4]` | Character OOV (`j` in V1 vocab) |
| 20 | Coin Change Min Coins | `coins=[1, 3, 4], amount=6` | `min_coins=2` | PASS |

### Known Limitation & Planned V4 Improvement
In Stage 1, the initial BPE vocabulary (`4,096` tokens) was trained on the first 8 algorithms, which did not contain standalone uppercase `Q` or lowercase `j`. Consequently, in Stage 3, `Quick Sort` decoded as `uick Sort` and `Dijkstra` decoded as `Dikstra`. Expanding the tokenizer's base character coverage and resizing the `4096 × 512` embedding matrix is the next planned milestone for V4.


8. Quick Inference Code (Run Locally or on Colab)
You can download the pre-trained weights (dsa_steplm_v3_best.pt), custom PyTorch architecture (model.py), and tokenizer (tokenizer.json) directly from Hugging Face and run inference in a few lines:



==>import importlib.util
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# 1. Download model files from Hugging Face
repo_id = "Ayush1029384756/DSA-StepLM-28M"
model_py = hf_hub_download(repo_id=repo_id, filename="model.py")
ckpt_path = hf_hub_download(repo_id=repo_id, filename="dsa_steplm_v3_best.pt")
tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")

# 2. Load custom PyTorch architecture & trained weights
spec = importlib.util.spec_from_file_location("model", model_py)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(ckpt_path, map_location=device)
model = mod.DSAStepLM(mod.DSAModelConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# 3. Generate a step-by-step execution trace
tokenizer = Tokenizer.from_file(tok_path)
prompt = "<|bos|>\nALGO: Binary Search\nINPUT: arr=[4, 11, 19, 27, 35, 48], target=35\nTRACE:\n"
ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)

out = model.generate(
    ids,
    max_new_tokens=160,
    temperature=0.05,
    eos_token_id=tokenizer.token_to_id("<|eos|>")
)
print(tokenizer.decode(out[0].tolist()).replace("<|bos|>", "").replace("<|eos|>", "").strip())




Author
Ayush Ranjan — B.Tech CSE (AI & ML)

Hugging Face: @Ayush1029384756

GitHub: @ayushranjan1808
