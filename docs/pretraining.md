# Pretrain a SmolVLA adapter generator

A training example says what a robot policy was trained to do and supplies its LoRA weights. First the generator learns to compress and reproduce those weights. Then it learns to predict their compact representation from the description. At deployment, a description and random seed are enough to produce a new adapter. Merge it once to run SmolVLA on its own.

## Dataset

Store one JSON object per line in `pairs.jsonl`. Use a stable task ID across paraphrases. Keep an entire task and each source adapter in one split, and supply both a training and a validation split. These example rows refer to files relative to the manifest.

```jsonl
{"task_id":"blue-block","split":"train","task_description":"A policy for sorting blue blocks into a cup on a dark table.","lora_state_dict":"adapters/blue.safetensors"}
{"task_id":"spilled-water","split":"val","task_description":"A policy for wiping spilled water with a sponge on a light table.","lora_state_dict":"adapters/sponge.safetensors"}
```

The state dictionary is a safetensors file. Each target module has two floating-point tensors, `<module>.lora_A.weight` of shape `[r, in]` and `<module>.lora_B.weight` of shape `[out, r]`. Their product must already include the adapter’s effective scale. For a standard PEFT checkpoint, use `import-peft` to read `adapter_config.json`, apply its scale and select the expert layers. The loader also reads the project’s existing `capability_description` and `adapter` fields. [PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)

A shared `schema.json` pins the base repository, revision, ordered module names, ranks and dimensions. Generate it with `weight-space-decoder schema schema.json --rank 16`. The published layout targets `model.vlm_with_expert.lm_expert.layers.<block>.self_attn.{q_proj,v_proj}` in blocks 0 through 15, query first. [Pinned SmolVLA checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)

| Target | A at rank 16 | B at rank 16 | Merged weight |
| --- | --- | --- | --- |
| Query in every block | [16, 720] | [960, 16] | [960, 720] |
| Value in even blocks | [16, 720] | [320, 16] | [320, 720] |
| Value in odd blocks | [16, 320] | [320, 16] | [320, 320] |

## Tensor shapes

Here `N` is batch size and `L` is the longest formatted description in that batch. The table uses rank 16 and the supplied `examples/pilot-config.json`. It uses two encoder, two denoiser and two decoder blocks, each with four attention heads. The larger library defaults use model width 256 and eight 128-value plan vectors.

| Operation | Input | Output with the pilot configuration |
| --- | --- | --- |
| Tokenize and encode text | N descriptions | Token IDs and mask [N, L], frozen projected features [N, L, 768] |
| Pool one sentence vector | Token features and mask | [N, D], D = 768, 512 or 256 |
| Pack a canonical adapter | 32 A/B pairs per sample | [N, 344, 2048], shared valid-value mask [344, 2048] |
| Stage 1 weight encoder | Packed, normalized weights | Hidden features [N, 344, 96], compact plan [N, 8, 48] |
| Stage 1 causal decoder | Shifted reference chunks and plan | Predicted chunks [N, 344, 2048] |
| Stage 2 diffusion | Noisy plan [N, 8, 48], timestep [N], sentence vector [N, D] | Predicted velocity [N, 8, 48] |
| Stage 3 sampling and generation | Gaussian noise [N, 8, 48] and sentence vector | Denoised plan [N, 8, 48], then 344 chunks of [N, 1, 2048] |
| Unpack and merge | Generated chunks with padding removed | 64 factor tensors and 32 matrix additions per adapter |

## Stage 1 learns to reproduce the original weights

Scaling A up and B down can preserve the same change to the robot policy. Pretraining balances each pair by factoring its effective update as `U S Vᵀ` and taking `B = U sqrt(S)` and `A = sqrt(S) Vᵀ`. The implementation uses thin QR factorizations followed by an SVD on a rank-sized matrix. It fixes the signs of the singular vectors. Repeated singular values can still admit multiple equivalent bases.

The loader flattens A, then B, in each layer’s saved order. It pads each factor separately into 2,048-value chunks. A rank-16 adapter contains 645,120 real values. The encoder reads all chunks, and eight learned queries collect a fixed-size plan. The causal decoder sees the plan and earlier reference chunks. Training randomly hides some earlier chunks so the decoder can learn to use the plan.

Let `T` be packed factors divided by their training-set RMS (root mean square), `M` the padding mask, and `T̂` the predicted chunks. The default training loss is

```text
L_factor = sum(M * (T̂ - T)²) / (N * sum(M))
L_update = mean over samples and layers of ||B̂Â - BA||²_F / max(||BA||²_F, 1e-8)
L_codec  = L_factor + 0.1 * L_update
```

The products use normalized factors. Comparing products supervises the actual update even when two pairs of factors look different. Stage 1 saves its final epoch in `codec.pt`.

## Stage 2 learns to predict compact plans from descriptions

The frozen text tower of Google’s pinned EmbeddingGemma 2 encodes each description with its sentence-similarity prefix. Average the raw vectors at real token positions, including the prefix. Keep the first D coordinates and L2-normalize, giving one unit-length vector per description. This uses Google’s Matryoshka ordering when D is 512 or 256. Dynamic padding and the mask exclude filler from the average. The 8,192-token limit includes the prefix and special tokens. [Google’s model card](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/README.md) · [Pooling configuration](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/1_Pooling/config.json)

Freeze the entire Stage 1 autoencoder. Cache its target plans and each sample’s sentence vector. Standardize plan channels using training examples only. Draw Gaussian noise ε and one timestep per example from the 100-step cosine schedule. With cumulative signal power ᾱ at that timestep, the inputs and loss are

```text
z_t = sqrt(ᾱ) * z_0 + sqrt(1 - ᾱ) * ε
v   = sqrt(ᾱ) * ε   - sqrt(1 - ᾱ) * z_0
L_diffusion = mean((planner(z_t, t, sentence) - v)²)
```

The projected sentence and timestep form two memory slots of shape [N, 2, 96]. Each noisy plan position can attend to both. Only the planner updates in this stage. Validation reuses fixed noise and timesteps each epoch. The lowest validation diffusion loss selects `generator.pt`, which also stores the frozen codec, text configuration, schema and normalization statistics.

## Stage 3 generates and merges an adapter

Start from seeded Gaussian noise and sample a plan using up to 20 deterministic DDIM steps by default. Undo plan standardization. The decoder begins with a learned start token and feeds back each generated chunk to predict the next. It caches prior attention keys and values, zeros padded positions, and restores the factor RMS before unpacking. For each targeted linear layer, the merger computes `W_merged = W_base + B @ A` in float32, casts back to the base dtype and writes a new policy directory with its processors. Running this policy requires only the ordinary SmolVLA inference path.

Use `evaluate` to score two paths on held-out adapters. `codec_delta_error` decodes the reference adapter’s own compact plan and measures compression plus decoding error. `generated_delta_error` generates the plan and adapter from the description alone. An unchanged base gives relative error 1.0 for nonzero reference updates above the denominator floor. Robot success requires separate behavior tests. The pinned policy outputs six action values per step. A seventh actuator requires a compatible action head and corresponding data.

## Run it

From the project root, use Python 3.11 or 3.12 and install the package with `pip install -e .`. The first real run needs the public model files available locally or through Hugging Face. Each command below uses a fresh output path.

```sh
# CPU-only wiring check with a miniature, randomly initialized local text model and synthetic data
weight-space-decoder sanity-check --output .runs/pretrain-demo

# Prepare seven public pairs, or supply your own pairs.jsonl and schema.json
weight-space-decoder prepare-public examples/public-pilot.jsonl .runs/pretrain-data

weight-space-decoder pretrain --manifest .runs/pretrain-data/manifest.jsonl \
  --schema .runs/pretrain-data/schema.json --config examples/pilot-config.json \
  --output .runs/pretrained --embedding-dim 768 --device auto
weight-space-decoder evaluate .runs/pretrained/generator.pt \
  --manifest .runs/pretrain-data/manifest.jsonl --output .runs/pretrained/evaluation.json
weight-space-decoder generate .runs/pretrained/generator.pt \
  --description 'A policy for sorting blue blocks into a cup on a dark table.' \
  --output .runs/pretrained/blue.safetensors
weight-space-decoder merge .runs/pretrained/blue.safetensors .runs/pretrained/smolvla-blue
```

The demo writes its own example manifest, adapters, checkpoints, merged synthetic model and `sanity.json`. It checks every input direction for each synthetic target layer by comparing a merged forward pass against separate base and LoRA computations.
