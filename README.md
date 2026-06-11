# JavaScript Code Feature Extraction via Sparse Autoencoders (SAEs)

This repository contains an implementation of a Sparse Autoencoder (SAE) trained on the internal activations of `gpt2` while processing JavaScript code. The objective is to extract sparse, interpretable features from the transformer's residual stream layer to study how language models represent programming concepts.

## Overview

- **Target Model:** GPT-2 (`transformer_lens`)
- **Activation Extraction Layer:** `blocks.10.hook_resid_post` (Layer 10 Residual Post-Activation)
- **Dataset:** `hchautran/javascript-small` (Streamed)
- **Architecture:** Standard Autoencoder with a ReLU activation layer constraint via an L1 penalty to enforce sparsity.

## 📁 Repository Structure

- `sae.py`: Main script containing the streaming activation buffer, SAE network, training loop, and feature inspection logic.
- `requirements.txt`: Necessary Python dependencies.

## 🛠️ Getting Started

### Prerequisites
Ensure you have Python 3.9+ and a CUDA-capable GPU (recommended for acceleration, though it falls back to CPU).

### Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
   cd YOUR_REPOSITORY_NAME

   
