# Architecture and tensor shapes

For the `pretrain` command, the planner reads one pooled EmbeddingGemma 2 vector per description. This page also covers the token-conditioned generators and their joint training commands. [Pretraining dataset, shapes and objectives](pretraining.md)

## What the planner reads

The training text describes the policy to generate: what it is trained to handle and where. A blue-brick training pair describes sorting blue LEGO into a blue cup on a dark tabletop with other colors present. This text is paired with the adapter weights. The original single-action demonstration command remains available for provenance. A recorded setting supports a description of the training data. Establishing success on a new layout requires separate evaluations.

The same description is used in planner warm-up, joint training, prompt-only training, held-out evaluation and example adapter generation. The dataset selects `capability_description` for the entire manifest. Previous prompt-only manifests still select `prompt`. The model records its training text field in the checkpoint. At inference the caller supplies a policy description via `--description`. The robot can still receive an action command later when executing the exported policy.

## Adapter format

`B` in tensor shapes is the number of examples in a batch. Within each LoRA pair, `A` and `B_lora` are matrices of shape `[rank, in]` and `[out, rank]`. `B_lora @ A` gives one update of shape `[out, in]` for a base linear weight.

| Target | Blocks | Width entering the projection | Width leaving the projection |
| --- | --- | ---: | ---: |
| `self_attn.q_proj` | 0 through 15 | 720 | 960 |
| `self_attn.v_proj` | Even blocks | 720 | 320 |
| `self_attn.v_proj` | Odd blocks | 320 | 320 |

The full module prefix is `model.vlm_with_expert.lm_expert.layers.<block>`. The schema lists q then v for each block, from block 0 to 15. The layout flattens A in row order followed by B, pads each factor separately, and splits them into tokens of 2,048 continuous values. For rank 16, this produces `[B, 344, 2048]` with 645,120 real values per example. The `[344, 2048]` mask marks the real values. [Official SmolVLA implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/smolvlm_with_expert.py) · [Published weights](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)

Many pairs of A and B give the same update. The importer first factors each side with thin QR, which reduces the singular value decomposition to a `rank × rank` matrix. For the effective update `U S Vᵀ`, it stores `A = sqrt(S) Vᵀ` and `B_lora = U sqrt(S)`. It folds `alpha/rank` in before splitting singular values and uses `alpha/sqrt(rank)` for rank-stabilized PEFT adapters. It fixes the sign of each pair using the largest-magnitude entry of the left singular vector. Exactly repeated singular values still allow equally valid rotations, so training also compares `B_lora @ A` directly. [Official PEFT guide](https://huggingface.co/docs/lerobot/peft_training)

## Train the decoder and its plan encoder

The planner needs examples of what a correct latent plan looks like. A small encoder learns to compress each training adapter into such a plan. This encoder is used during training and diagnostics. The default shapes are below.

| Part | Input | Output |
| --- | --- | --- |
| Token projection and two bidirectional Transformer blocks | `[B, 344, 2048]` | `[B, 344, 256]` |
| Eight learned queries pool all weight tokens | `[B, 344, 256]` | `[B, 8, 128]` |
| Four causal decoder blocks with cross-attention to the plan | Shifted `[B, 344, 2048]` and plan `[B, 8, 128]` | `[B, 344, 2048]` |

Before learning, the trainer divides factors by the root mean square of the training set’s real values. The decoder is trained to predict the next token given the plan and earlier tokens, with some earlier tokens randomly erased so the plan can contribute useful information. It starts generation with a learned token. Every subsequent prediction uses its previously generated values and the full plan. During generation it stores attention keys and values already computed, so it can generate one new token at a time.

The loss is masked mean squared error on normalized factors plus `0.1` times the mean over layers of the relative squared update error. The update loss for one layer is `||B_pred A_pred - B_ref A_ref||²_F / max(||B_ref A_ref||²_F, 1e-8)`. It uses `rank × rank` products to compute the same quantity without allocating `[out, in]` arrays for every layer and example. This loss handles differences in factor orientation that leave the actual update unchanged.

## Stage 1 at inference | Plan from text

For the planner warm-up, freeze the encoder and decoder and encode the adapter examples once. Standardize each latent channel with its mean and standard deviation over training plans. The frozen EmbeddingGemma 2 text encoder returns `[B, L, 768]` with a `[B, L]` text mask, where `L` is the longest tokenized description in that batch. The planner projects those vectors to its model width (256 by default, 96 in the pilot). Four Transformer blocks let the eight noisy plan vectors attend to each other and to the prompt. A sinusoidal embedding tells the blocks how much noise is present.

At training time, pick a time from a 100-step cosine schedule. Mix the clean plan and Gaussian noise as `x_t = sqrt(alpha_t) x_0 + sqrt(1-alpha_t) e`. Train with mean squared error against `sqrt(alpha_t) e - sqrt(1-alpha_t) x_0`. This target lets the reverse process estimate the clean plan without dividing by a small number. At inference, start with Gaussian noise of shape `[B, 8, 128]` and run deterministic DDIM updates with a chosen seed and number of steps. Finally undo the latent normalization. [Pinned MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

## Train the planner and decoder together

Once warm-up finishes, the target plan encoder, its normalization statistics and the text encoder stay fixed. In each batch the planner predicts velocity `v_hat` at one sampled noise level. Recover the predicted clean plan as `x0_hat = sqrt(alpha_t) * x_t - sqrt(1 - alpha_t) * v_hat`. Undo latent standardization and pass that plan directly into the decoder's cross-attention. The decoder reads earlier reference tokens, with random history erasure during training. An incorrect output token sends a gradient through the decoder, the predicted clean plan and the planner that produced it.

One optimizer step minimizes `velocity_MSE + masked_factor_MSE + delta_weight * relative_BA_error`. The default `delta_weight` is 0.1. The first training batch measures the gradient of the two reconstruction terms alone at each output projection, then checks the total gradient and the actual parameter change after the step. A regression test also backpropagates the matrix-product error by itself.

Validation uses the same prompts, sampled noise levels and noise values each epoch, with history erasure disabled. The trainer measures the combined loss before the first update and after each epoch. It retains the earliest minimum and stops on the first strict increase. The separate generation score measures the whole inference path, including all diffusion sampling steps and all 344 predicted weight tokens. An improvement in the training criterion need not improve this score.

## Stage 2 at inference | Generate and merge weights

The causal decoder reads the sampled plan and writes one continuous token at a time. It emits A then B for every layer. It clears padding before feeding a token back. The generator undoes factor normalization and writes the matrices with their schema into a safetensors file. The merge command opens the pinned base checkpoint, adds `B_lora @ A` to each selected weight in float32, then restores each original data type. Small updates can round away in lower-precision weights. The export includes the standard LeRobot model and processor files. It runs the generator once per task and does not require it during policy inference.

## Fine-tune on prompt-generated weights

`train-text-only` begins with a trained generator. For each training prompt, the frozen text encoder provides token features. The planner starts from fresh Gaussian noise and takes the same 20 denoising steps as pilot inference. The decoder generates all 344 tokens from its own history. Both models run with dropout disabled. During backpropagation, the decoder's cache appends its attention keys and values without overwriting past values needed for gradients. The error reaches the planner through every sampled step and the decoder through the entire token sequence. Training processes one adapter at a time.

The loss for a task is the mean of the 32 layers' relative squared matrix-update errors defined above. The reference adapter enters only this calculation. The validation score averages those task errors over the two held-out prompts. Each prompt starts with fixed noise (seed 17) at the baseline and after every epoch. The first increase ends the run and the earliest lowest-scoring checkpoint is kept. A fixed-seed evaluation on training examples is logged alongside validation so the same training inputs can be compared before and after an epoch. This score measures weight reconstruction. Measuring grasp or placement success requires policy observations and actions.

## Text length and training hints

New generators use the text tokenizer and text-only tower of Google’s frozen EmbeddingGemma 2. Each capability description receives Google’s sentence-similarity prefix, `task: sentence similarity | query: `. Each token provides 768 features. Before cross-attention we scale its vector to a root-mean-square magnitude of one, preserving its direction and keeping the new projection’s inputs on a consistent scale. The planner uses all real tokens. Training and inference use the same formatting, dynamically pad to the longest description in the batch, and check the model’s published 8,192-token limit including prefix and special tokens. Planner warm-up caches each description’s real tokens and repads after shuffling. Earlier checkpoints record MiniLM, which loads with 384 features per token, the original plain descriptions and a 512-token limit. [Pinned EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e)

When changing text encoders, the refit restores the original generator weights and initializes a fresh planner text projection. For each original training adapter, the frozen compressor still supplies the same eight 48-value target vectors. The planner and decoder first train together against these targets, reference factors and matrix updates. The 40-epoch continuation starts from the last refit weights. Every update uses the completed adapter’s relative matrix error, and both networks receive gradients. The text encoder, target compressor and SmolVLA base stay fixed throughout.

With `--hint-fade-epochs N`, the trainer runs exactly N more full-generation epochs. It appends the demonstration command to a seeded random subset of training descriptions each epoch. In epoch e of the continuation, the number receiving a hint is `round(train_count * (N - e) / (N - 1))`. The only source of weight tokens is the decoder’s own predictions. Fixed-seed scoring always uses the description by itself. The original checkpoint can win the best-score comparison and the final checkpoint is saved separately. `--lr-scale` applies the same multiplier to both optimizer groups. The usual first-rise behavior applies when the fixed run option is omitted.

## Design references

Text-to-LoRA demonstrates prompt-conditioned hypernetworks that directly predict adapters for language models. It uses Apache-2.0 and a different model and training stack. Neural Network Diffusion studies fitting an autoencoder before diffusion in weight space. Its public research repository does not show a license, so it served as a design reference. HyperKohaku is an Apache-2.0 image-conditioned generator with pre-optimized person-specific adapters and a different set of dependencies. This project implements its own PyTorch model for the fixed SmolVLA targets. [Text-to-LoRA](https://github.com/SakanaAI/text-to-lora) · [Neural Network Diffusion](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion) · [HyperKohaku](https://github.com/KohakuBlueleaf/HyperKohaku)
