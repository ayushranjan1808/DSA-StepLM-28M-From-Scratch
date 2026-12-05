# DSA-StepLM-28M: Pre-Training an Algorithmic Reasoning LLM From Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayushranjan1808/DSA-StepLM-28M-From-Scratch/blob/main/DSA_StepLM_28M_From_Scratch.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DSA--StepLM--28M-yellow)](https://huggingface.co/Ayush1029384756/DSA-StepLM-28M)
[![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c)](https://pytorch.org/)

**DSA-StepLM-28M** is a **27.80 Million parameter** Llama-style Causal Transformer built and pre-trained **from random initialization (zero pre-trained weights)** in pure PyTorch. Unlike standard fine-tuned models, every component—from the synthetic execution-trace corpus and custom Byte-level BPE tokenizer to the RoPE/RMSNorm/SwiGLU Transformer architecture and AdamW cosine pre-training loop—was engineered from the ground up to generate **step-by-step Data Structures & Algorithms (DSA) dry-runs** and **Big-O complexity analysis**.

---

## Project Architecture & End-to-End Pipeline

### Step 1: Programmatic Execution-Trace Corpus Generation
To teach a small language model true algorithmic state transitions rather than surface memorization, a deterministic trace generator was built in Python across **20 core DSA algorithms**:
- **Searching & Two-Pointer:** Binary Search, Two Pointers Pair Sum, Fixed Sliding Window Max Sum, Two Pointer Palindrome
- **Sorting:** Bubble Sort, Selection Sort, Insertion Sort, Merge Sort, Quick Sort (Lomuto Partition)
- **Dynamic Programming:** Climbing Stairs (1D DP), 0/1 Knapsack (1D DP), Coin Change (Minimum Coins DP), Kadane's Maximum Subarray
- **Graphs:** BFS Graph Traversal (Queue state tracking), DFS Graph Traversal (Stack state tracking), Dijkstra Shortest Path (Priority Queue relaxation)
- **Number Theory & Data Structures:** Euclidean GCD (Chain-of-Thought Scratchpad), Sieve of Eratosthenes, Binary Exponentiation ($a^b \bmod m$), Stack Valid Parentheses

**Corpus Scale:** 189,000 verified traces split 95%/5% into training and validation sets, packed into flat memory-mapped binary files (`train.bin`, `val.bin` using `uint16`) for zero-RAM-overhead streaming during pre-training.

### Step 2: Custom Byte-Level BPE Tokenizer (`vocab_size = 4,096`)
Standard general-purpose tokenizers (50k–128k vocab) waste embedding parameters on natural language words unnecessary for symbolic execution. A domain-specific **Byte-level BPE tokenizer** was trained from scratch on the DSA corpus with:
- Special control tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`
- Compact `4,096` vocabulary optimized for array brackets, variable assignments (`low=`, `high=`, `mid=`, `dp=`), state transitions (`->`), and asymptotic notation (`O(n log n)`).

### Step 3: Llama-Style Causal Transformer Architecture (27.80M Params)
Implemented from scratch in `model.py` using pure PyTorch without Hugging Face `transformers` model wrappers:
- **Parameters:** `27,795,968` (~27.80M) initialized from random Gaussian weights ($\mathcal{N}(0, 0.02)$)
- **Dimensions:** `8` Transformer blocks, `8` attention heads (`head_dim = 64`), `d_model = 512`, `context_length = 512`
- **Modern LLM Components:**
  - **RoPE (Rotary Position Embeddings)** for relative positional awareness across multi-step array indices
  - **RMSNorm** (pre-normalization) for stable gradient flow
  - **SwiGLU MLP** (`hidden_dim = 1,376`) for expressive non-linear gating
  - **Weight Tying** between token embeddings and the output LM head to maximize parameter efficiency

### Step 4: Multi-Stage Pre-Training & Chain-of-Thought Scratchpad Fix
Trained on an **NVIDIA Tesla T4 GPU** using mixed precision (`fp16`), `AdamW` ($\beta_1=0.9, \beta_2=0.95$, `weight_decay=0.1`), linear warmup, cosine learning rate decay, and gradient norm clipping (`max_norm=1.0`):

| Training Stage | Scope | Steps | Train Loss | Best Val Loss | Key Milestone |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Init (Step 0)** | Random Weights | 0 | 8.4142 | 8.4116 | Theoretical random baseline ($\ln(4096) \approx 8.31$) |
| **Stage 1 (V1)** | 8 Core Algorithms (120k traces) | 4,500 | 0.1670 | 0.1685 | Learned structured trace syntax & 87.5% accuracy |
| **Stage 2 (V2)** | Expanded to 16 Algorithms (160k traces) | 3,500 | 0.1326 | 0.1315 | Zero catastrophic forgetting; 93.8% (15/16) accuracy |
| **Stage 3 (V3)** | Expanded to 20 Algorithms + CoT GCD (189k traces) | 2,500 | 0.1242 | **0.1233** | Resolved modulo arithmetic slips via scratchpad steps |

**Solving Modulo Arithmetic via Scratchpad Decomposition:**
In V1/V2, direct modulo steps like `96 % 36 = 24` occasionally slipped because multi-digit division and remainder subtraction had to happen in a single forward pass. Restructuring Euclidean GCD traces into explicit intermediate steps (`96 = 36 * 2 + 24 (diff 96-72=24) -> rem=24`) enabled the 28M model to compute intermediate quotients and differences accurately on unseen inputs.

---

## Unseen Multi-Algorithm Benchmark (`90.0%` / `18/20` Exact Match)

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
|
