# Grouped public SmolVLA adapters

The [source list](../examples/grouped.jsonl) contains 42 adapters from 25 Hugging Face accounts. Each row pairs a description of a skill and its setting with one adapter. The 98 original demonstration commands stay in `commands`, with the first recorded in `prompt`. Only `capability_description` describes the adapter to the generator. A policy trained on several commands has one row.

| Skill | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Move a colored block to a specified box | 7 | 1 | 1 |
| Serve food or handle drinks | 7 | 1 | 0 |
| Grasp an object | 1 | 1 | 1 |
| Put an object in a container | 7 | 0 | 0 |
| Place or stack objects on targets | 3 | 1 | 4 |
| Use tools or operate fixtures | 6 | 1 | 0 |
| **Total** | **31** | **5** | **6** |

For example, the [green to beige model](https://huggingface.co/plzsay/2green_to_beige_64lora/tree/ec2151a2e597a0298e8881a8819f22a2542ba8ca) is reserved for testing. Its [recorded commands](https://huggingface.co/datasets/plzsay/2green_to_beige/blob/ad38274eb02793b070ba5675c8cdbf915d9b2ed1/meta/tasks.parquet) specify a green block and beige box. The [dataset metadata](https://huggingface.co/datasets/plzsay/2green_to_beige/blob/ad38274eb02793b070ba5675c8cdbf915d9b2ed1/meta/info.json) names the overhead and wrist cameras. Training includes green to gray and yellow to beige from the same account. This tests a new combination of familiar objects in a related setting. It cannot establish generalization to a new lab.

## What qualifies

The December 12, 2026 search covered 22,431 unique model repositories using SmolVLA and SO-101 names, the SmolVLA tag and base model links. Of those, 822 included a file named `adapter_config.json`. Filtering by public Apache-2.0 or MIT tags and excluding tagged bases other than SmolVLA left 438 candidates, including 202 from one account with repeated settings. The final list keeps one adapter per selected task. It includes the seven [pilot rows](../examples/public-pilot.jsonl) in their original splits. This is a curated sample. Searches can miss repositories that do not describe their contents.

Each selected repository declares Apache-2.0 for the adapter and identifies `lerobot/smolvla_base` as its base in the PEFT configuration. Each source checkpoint has all 37 standard LoRA pairs. The corresponding training configuration identifies the same dataset as the model card. Each description is grounded in that dataset's task strings and recorded camera names, with the original video evidence retained for the pilot descriptions. These sources document training intent. They do not establish a success rate.

Every dataset lists the same ordered six actions, from shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll to gripper position. Eight datasets explicitly identify `so101_follower`. The other 34 report `so_follower`, which leaves the exact arm version unresolved. A common joint order does not establish common units, camera placement or normalization. The original policy settings and processors stay with each source adapter.

The manifest freezes both Hub revisions used for this review. The PEFT configurations omit the exact original base revision. The generated schema uses the project's [pinned base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6). The dataset revision records the evidence consulted. It may differ from the revision the uploader used for training. The preparation command checks unique task IDs, source repositories, datasets, descriptions and weight hashes, and rejects commands repeated across splits. Shared collectors, similar tasks and overlapping scenes can still make some test examples easier.

## Rebuild the training files

Run in the project environment. This reads public model files and verifies each adapter's SHA-256 digest. It does not download demonstration videos. Use a fresh output directory for a new run.

```sh
OMP_NUM_THREADS=1 python -m weight_space_decoder.corpus examples/grouped.jsonl .runs/corpus
```

Add `--local` to reuse an existing `.runs/corpus/peft/<id>/` collection without network access. The output has `manifest.jsonl` for training and validation, a separate `test.jsonl` with the six reserved tasks, and the ordered `schema.json`. Exported training targets live in `adapters/`. Each prepared row reports the original rank, scaling, and mean share of the original update retained across layers. `retained-energy.json` records every layer.

[LeRobot's SmolVLA defaults](https://github.com/huggingface/lerobot/blob/main/docs/source/peft_training.mdx) target the query and value projections in 16 expert blocks, plus the state, action input, two time and action output projections. [PEFT's conversion guide](https://github.com/huggingface/peft/blob/main/docs/source/package_reference/lora_conversion.md) describes the loss from reducing rank. The preparation code uses the project's PyTorch factorization and reads SafeTensors directly. It applies each published scale, `alpha / rank`, to the effective update. It pads rank 8 with zeros, preserves rank 16 and keeps the strongest 16 singular directions at rank 32 or 64. For narrow state and action projections it first removes redundant dimensions without changing the product.

One original adapter has rank 8, 14 have rank 16, two have rank 32 and 25 have rank 64. The rank-16 targets retain **97.35%** of squared update magnitude on average, weighting each layer and adapter equally. The lowest adapter mean is 86.58% for the orange stick. A CPU audit compared all 1,554 prepared matrix products with the original scaled products. For ranks up to 16, the largest relative squared difference was below 1.02 × 10⁻¹². Across all ranks, the measured share lost matched the reported value within 3.24 × 10⁻⁷. These are conversion checks. A generator trained on these files can still make additional errors.

A fresh Hub download reproduced both manifests, the schema and all 42 training targets byte for byte on the same machine. Run the offline unit checks with the command below.

```sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_corpus.py -v
```

## Four additional tasks

[Four new sources](../examples/grouped-extra.jsonl) cover picking a pen by color, putting a clip in a container, placing five blocks in sequence and putting a marked object in a bin. They were reserved for a second evaluation after using the earlier six test rows to develop a blend. No source repository, dataset, task ID, weight hash or description in this group occurs in the earlier 42. The second group has its own [prepared test file](../.runs/corpus-extra/test.jsonl).

Together the two lists contain 46 Apache-2.0 adapters from 27 accounts and 103 recorded commands. Eight specify `so101_follower` and 38 specify `so_follower`. There are 9 container tasks, 9 placement or stacking tasks, 9 colored block tasks, 8 food or drink tasks, 7 tool or fixture tasks and 4 grasping tasks. One original rank is 8, 15 are 16, 4 are 32 and 26 are 64. Averaged equally over layers and adapters, 97.51% of the squared update magnitude survives the conversion to rank 16.

Only the [separate combined model](../.runs/quad-so101/deploy-data/manifest.jsonl) trains on all 46 public rows and both simulation examples. The original split is preserved in each row. [Training instructions](so101-training.md)

## Additional checkpoint search

The [follow-up search](more-loras.md) found 73 distinct compatible weight updates. They are cataloged separately to keep repeated demonstrations and test tasks out of the original training split.
