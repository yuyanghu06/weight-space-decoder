# Additional SmolVLA LoRAs

I found **73 additional sets of weights** that fit the project's 37 layers. Together with the 46 original public adapters, this gives 119 distinct weight updates. The new files mainly show different ways to train skills we already have. I found no verified new task family among the 64 with public command and joint records.

[Browse the CSV](../.runs/search-more/catalog.csv) · [Source catalog](../examples/lora-candidates.jsonl) · [Download all 73 converted adapters](../.runs/search-more/smolvla-73.zip)

## Best matches for SO-101

These three use dataset IDs outside our existing list, name the SO-101 explicitly and have two camera views. Each was independently downloaded twice or checked against a previous download. The converted weights matched byte for byte. Related tasks are already in training. The episode counts come from dataset metadata and may include overlapping recordings.

| Public adapter | Recorded task | Episodes |
|---|---|---:|
| [Bread](https://huggingface.co/chy626/bread_plate_smolvla_lora/tree/1b098544274bb09e27acbea84a52e521d925dddc) | [Put bread on a plate](https://huggingface.co/datasets/chy626/bread_plate_merged1/tree/f50f953adbe5c3054cec6163434c74facd16bce5) | 400 |
| [One or more bananas](https://huggingface.co/chy626/banana_s_plate_new_smolvla_lora/tree/e304d1b09e69ef858e16294b4949b56140a38421) | [Put one banana or all visible bananas on a white plate](https://huggingface.co/datasets/chy626/banana_plate_merged_new_0/tree/9f5643d601fd9c5b8e3b75663a564e13611cc946) | 150 |
| [All bananas](https://huggingface.co/chy626/bananas_plate_merged_smolvla_lora/tree/9e488dd255d607b646cf3c5150d250962f9e280f) | [Put all visible bananas on a plate](https://huggingface.co/datasets/chy626/bananas_plate_merged_0/tree/807d156146fa2719ca0e4652881e8cb89a77c0da) | 100 |

[Importable source list](../examples/so101-alternatives.jsonl) · [Prepared weights and original PEFT files](../.runs/search-more/so101/)

To rebuild just those three from the project root, use a fresh folder.

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m weight_space_decoder.corpus examples/so101-alternatives.jsonl .runs/so101-alternatives
```

The original train, validation and test lists are unchanged. These three are alternatives for measuring how much a learned skill varies across training runs. Adding many near-identical instructions with different target weights can give the generator conflicting examples.

## What else turned up

| Robot evidence | Files | Meaning |
|---|---:|---|
| Explicit SO-101 | 22 | The three above plus 19 versions of the same purple-cube dataset |
| Generic SO arm | 42 | Same six ordered joints. The exact arm version is unspecified |
| Dataset unavailable | 9 | The weights fit. The joint names and original task records could not be verified |

Of the 64 documented files, 34 reuse an existing dataset ID. The other 30 name 21 different datasets. I compared the data and video file hashes from Hugging Face across all 67 dataset IDs. For example, the [100-episode five-block set](https://huggingface.co/datasets/eslab1234/task1_hybrid_5blocks_v3_100ep_merged) shares ten files with the [330-episode test source](https://huggingface.co/datasets/eslab1234/task1_hybrid_5blocks_v3_330ep_merged). Different file hashes can still hide the same demonstrations after editing or repacking.

| Related split | Same dataset ID | Different dataset ID |
|---|---:|---:|
| Training | 28 | **17** |
| Validation | 3 | 9 |
| Test | 3 | 4 |

For the broadest training shortlist, filter the CSV to `related_split=train` and `same_dataset=False`. That leaves 17 adapters from 13 dataset IDs across seven familiar tasks. Keep the 19 validation and test relatives separate. Eighteen repeat a command and the nineteenth describes the same five-block order differently. Leave the nine undocumented files out of supervised training.

## How I checked

The December 12, 2026 Hub search covered 56,730 unique model IDs across overlapping base-model, robotics, LeRobot and name queries. I also checked previously skipped settings and intermediate checkpoints. This was a targeted search and can miss untagged uploads. An additional GitHub and project-page review found no further drop-in SO-101 matches.

Of 81 shortlisted files, seven duplicated weights and one contained only a Git LFS pointer. All 73 accepted files had an Apache-2.0 tag, declared `lerobot/smolvla_base`, and contained the expected 74 tensors. They came from 70 model repositories. Their original ranks range from 8 to 128. The original training revision of the base was unspecified. The saved schema uses the project's pinned revision.

I checked the actual weight changes before and after conversion by multiplying the two LoRA matrices with the published scale. All 5,986 comparisons involving a new file were distinct. All 22 pairs with similarity above 0.95 shared a dataset. Rank 16 retained 97.28% of the squared update size on average, weighting every layer and adapter equally. That percentage measures conversion accuracy. None of the new files were tested for robot performance.

The JSONL catalog records pinned sources, checksums, configuration, command text and documented task descriptions. For intermediate weights, use `checkpoint_step` for the saved step and `configured_steps` for the scheduled training length. `adapter` is relative to the extracted ZIP or the local `.runs/search-more` folder. The archive contains converted matrices in this project's format. The original PEFT sources are linked in `model_url`. No training job was started.

[Independent weight comparisons](../.runs/search-more/local/products.json) · [Metadata audit](../.runs/search-more/local/metadata-check.json) · [Other releases checked](../.runs/search-more/external/README.md)
