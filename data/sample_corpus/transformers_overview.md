# Transformer Models and Local Inference

The Transformer architecture relies on multi-head self-attention to model long-range token dependencies in parallel during training and autoregressive decoding during inference.

## Attention Scaling

Scaled dot-product attention computes `softmax((Q K^T) / sqrt(d_k)) V`. Standard self-attention has `O(n^2)` time and memory complexity in sequence length `n`, which motivates FlashAttention and KV-cache quantization for long RAG prompts.

## Local Serving with Mistral-7B

Mistral-7B-Instruct uses Grouped-Query Attention (GQA) and Sliding Window Attention (SWA) to reduce KV-cache memory overhead during inference. Serving quantized checkpoints (such as 4-bit GGUF via Ollama or AWQ via vLLM) allows predictable local latency, zero external API data egress, and reproducible evaluation benchmarks.
