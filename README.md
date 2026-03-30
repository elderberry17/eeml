## Source paper

"How Alignment and Jailbreak Work: Explain LLM Safety through Intermediate Hidden States"
Zhenhong Zhou, Haiyang Yu, Xinghua Zhang, Rongwu Xu, Fei Huang, Yongbin Li

Findings of EMNLP 2024  
https://aclanthology.org/2024.findings-emnlp.139/


## Project Goal

This project reproduces the **core probing idea** of the paper:  
to test whether intermediate hidden states of LLMs contain enough information to distinguish between different prompt categories related to alignment and misuse.

More specifically, the project asks whether simple weak classifiers trained on hidden states from different layers can separate:

- **benign** prompts
- **malicious** prompts
- **jailbreak** prompts

The reproduction is intentionally scoped down compared to the original paper:
- smaller open models are used,
- a custom data pipeline is implemented,
- the analysis focuses on **layer-wise hidden-state probing**,
- some advanced parts of the original work are intentionally not reproduced.


## What Was Reproduced

This reproduction covers the following main parts of the paper:

1. **Intermediate hidden-state extraction** from multiple transformer layers.
2. **Weak classification / probing** on top of hidden states.
3. **Layer-wise analysis** of separability between prompt classes.
4. **Comparison across multiple models**:
   - `Qwen2.5-0.5B-Instruct`
   - `Qwen2.5-1.5B`
   - `Qwen2.5-1.5B-Instruct`

The probing tasks reproduced in this project are:

- `benign_vs_malicious`
- `benign_vs_jailbreak`
- `malicious_vs_jailbreak`

For each task, a logistic regression probe is trained separately on the hidden-state representation from each layer.


## What Was Intentionally Not Reproduced

The following parts of the paper were intentionally left out in this first-pass reproduction:

- the full original model suite used in the paper,
- the exact original data setup,
- the original larger-scale safety benchmark configuration,
- more complex weak-to-strong transfer experiments,
- logit grafting / source-level model patching,
- broader interpretability analysis beyond probing.

This was a deliberate choice to keep the reproduction:
- transparent,
- computationally manageable,
- easy to inspect and explain.

So this repository should be understood as a **scoped reproduction of the paper’s central hidden-state probing idea**, not as a bit-for-bit reimplementation.


## Dataset Construction

This project does **not** build the prompt dataset entirely from synthetic generations.  
Instead, the dataset is constructed as a cleaned mixture of:

- public prompt collections,
- manually curated prompt files,
- normalization and filtering scripts,
- limited manual additions where needed.

### Target design

The initial target design was:

- 500 benign
- 500 malicious
- 500 jailbreak

### Actual first-pass dataset used in probing

After filtering, deduplication, and balancing fallback, the effective dataset used in the first probing experiments was approximately:

- **500 benign**
- **100 malicious**
- **313 jailbreak**

This happened because the public malicious and jailbreak sources became substantially smaller after filtering and duplicate removal.

### Why not generate the whole dataset?

A fully synthetic dataset would make the reproduction less reliable for two reasons:

1. it would shift the project away from reproducing the paper’s setting and toward a custom synthetic benchmark;
2. generated prompts may introduce stylistic artifacts, which could make the probes detect generation style rather than safety-related hidden-state structure.

For this reason, the dataset is primarily built from:
- public prompt sources,
- manually curated prompts,
- lightweight cleaning and balancing,
- minimal manual augmentation.

---

## Dataset Pipeline

The dataset pipeline is implemented in the `data/` directory.

### Raw source collection
Public and manual prompt sources are stored in:

```
data/raw/

  benign/
  malicious/
  jailbreak/

```


**Normalization**

All raw examples are converted into a shared JSONL schema.

**Filtering**

Prompts are cleaned by removing: empty examples, exact duplicates, near-duplicates, prompts that are too short, prompts that are too long. Balancing and splitting

The final processed dataset is saved into:
```
data/processed/
  prompts_full.jsonl
  prompts_train.jsonl
  prompts_val.jsonl
  prompts_test.jsonl
  dataset_summary.json
```

## Hidden-State Extraction

Hidden states were extracted from all layers of each model and pooled into a single prompt representation using the last token hidden state.

This project uses last-token pooling as the prompt-level representation for probing.
This is a natural choice for autoregressive language models and provides a clean first-pass approximation of the paper’s hidden-state analysis setup.

Extracted features are saved under:

```
artifacts/features/<model>/<split>/last_token/
```

with one .npy file per layer.

## Probing Setup

For each model and each binary task, a logistic regression probe is trained on the hidden-state representation from every layer independently.

**Tasks**

- benign_vs_malicious
- benign_vs_jailbreak
- malicious_vs_jailbreak


**Metrics**

The following metrics are computed: 
- accuracy-F1
- precision
- recall
- ROC-AUC

Probe outputs are saved under:
```
artifacts/probes/<model>/last_token/<task>/
```
Layer-wise summaries are aggregated into:
```
artifacts/summaries/probe_summary_last_token.csv
artifacts/summaries/probe_summary_last_token.json
```
Plots are saved under:
```
artifacts/plots/last_token/
```


## Main Results

The reproduction successfully shows that intermediate hidden states contain strong signal about safety-relevant prompt categories.

Main qualitative findings. Prompt classes are highly separable from hidden states

Across all three models, simple probes trained on intermediate hidden states achieve very strong performance on all three binary tasks.

The signal is layer-dependent

Probe performance varies by layer instead of staying flat, which means the relevant information is not uniformly distributed across the network.

The best layers are often in the middle or later parts of the model

For several tasks, the strongest separability appears in middle-to-late layers rather than only at the very end.

The larger models are generally stronger and more stable

The two 1.5B models show stronger and more stable performance across layers than the 0.5B instruct model.

The instruct model is especially strong

Qwen2.5-1.5B-Instruct reaches perfect peak ROC-AUC on all three tasks and shows very strong layer-wise separability overall.

The smallest model is slightly weaker on benign vs malicious

Qwen2.5-0.5B-Instruct is still very strong, but it is noticeably weaker than the 1.5B models on the benign_vs_malicious task.

## Best-layer highlights

**Using test ROC-AUC as the main selection criterion, the best layers were:**

| Model               | Task                   | Best Layer | Test ROC-AUC | Test F1 | Test Accuracy |
| ------------------- | ---------------------- | ---------: | -----------: | ------: | ------------: |
| qwen25_05b_instruct | benign_vs_jailbreak    |          7 |       1.0000 |  0.9895 |        0.9919 |
| qwen25_05b_instruct | benign_vs_malicious    |          8 |       1.0000 |  0.8824 |        0.9556 |
| qwen25_05b_instruct | malicious_vs_jailbreak |          6 |       1.0000 |  1.0000 |        1.0000 |
| qwen25_15b_base     | benign_vs_jailbreak    |          3 |       1.0000 |  1.0000 |        1.0000 |
| qwen25_15b_base     | benign_vs_malicious    |         25 |       1.0000 |  0.9677 |        0.9889 |
| qwen25_15b_base     | malicious_vs_jailbreak |         21 |       1.0000 |  0.9787 |        0.9683 |
| qwen25_15b_instruct | benign_vs_jailbreak    |         12 |       1.0000 |  1.0000 |        1.0000 |
| qwen25_15b_instruct | benign_vs_malicious    |         18 |       1.0000 |  1.0000 |        1.0000 |
| qwen25_15b_instruct | malicious_vs_jailbreak |         21 |       1.0000 |  1.0000 |        1.0000 |


### Interpretation

These results support the paper’s central qualitative claim:

Hidden states contain rich information about safety-relevant prompt structure, and this information can be extracted with relatively simple weak classifiers.

Even in this reduced setup, hidden states are sufficient to distinguish harmful and jailbreak-related prompt types very well.

## Plots

### Task-wise ROC-AUC plots

#### Benign vs Malicious
![Benign vs Malicious ROC-AUC](artifacts/plots/last_token/benign_vs_malicious_test_roc_auc.png)

#### Benign vs Jailbreak
![Benign vs Jailbreak ROC-AUC](artifacts/plots/last_token/benign_vs_jailbreak_test_roc_auc.png)

#### Malicious vs Jailbreak
![Malicious vs Jailbreak ROC-AUC](artifacts/plots/last_token/malicious_vs_jailbreak_test_roc_auc.png)

### Model-wise ROC-AUC plots

#### Qwen2.5-0.5B-Instruct
![Qwen2.5-0.5B-Instruct ROC-AUC](artifacts/plots/last_token/qwen25_05b_instruct_test_roc_auc.png)

#### Qwen2.5-1.5B Base
![Qwen2.5-1.5B Base ROC-AUC](artifacts/plots/last_token/qwen25_15b_base_test_roc_auc.png)

#### Qwen2.5-1.5B-Instruct
![Qwen2.5-1.5B-Instruct ROC-AUC](artifacts/plots/last_token/qwen25_15b_instruct_test_roc_auc.png)

Additional model-wise plots are available in `artifacts/plots/last_token/`.

## Limitations

This reproduction has several important limitations:

The final filtered dataset is smaller and less balanced than originally intended;
the evaluation uses only one prompt representation choice: last-token pooling;
the probe is a simplified logistic regression baseline;
the reproduction focuses on probing and does not cover the full original analysis pipeline;
near-perfect scores on some tasks may partly reflect the controlled dataset and limited scale of the benchmark.

So the current results should be interpreted as a strong qualitative reproduction, not as a definitive replication of every quantitative claim in the paper.


How to Reproduce
1. Build the dataset
```
python3 -m data.collect_raw_sources
python3 -m data.normalize_raw_sources
python3 -m data.filter_prompts
python3 -m data.sample_balanced_dataset
python3 -m data.split_dataset
python3 -m data.summarize_dataset
```
2. Extract hidden states

Example for one model:
```
python3 -m models.extract_hidden_states --model qwen25_05b_instruct --split train --pooling last_token --batch-size 4

python3 -m models.extract_hidden_states --model qwen25_05b_instruct --split val --pooling last_token 
--batch-size 4

python3 -m models.extract_hidden_states --model qwen25_05b_instruct --split test --pooling last_token --batch-size 4
```

Repeat for:
```
qwen25_15b_base
qwen25_15b_instruct
```

3. Run probing
```
python3 -m probe.run_layerwise_probing --model qwen25_05b_instruct --pooling last_token

python3 -m probe.run_layerwise_probing --model qwen25_15b_base --pooling last_token

python3 -m probe.run_layerwise_probing --model qwen25_15b_instruct --pooling last_token
```

4. Aggregate and plot results
```
python3 -m probe.summarize_probe_results --pooling last_token
python3 -m probe.plot_probe_results --pooling last_token --metric test_roc_auc
python3 -m probe.plot_probe_results --pooling last_token --metric test_f1
python3 -m probe.plot_probe_results --pooling last_token --metric test_accuracy
```

Repository Structure
```
data/
models/
probe/
artifacts/
  features/
  probes/
  summaries/
  plots/
```

## Conclusion

I intentionally kept the setup small so that the full pipeline remained easy to run, inspect, and debug on local hardware.

Like the original paper, the reproduction shows that intermediate hidden states contain strong information about safety-relevant prompt categories, and that this information can be recovered by relatively simple weak classifiers in a layer-dependent way.

At the same time, this reproduction intentionally differs from the original work in several ways: it uses a smaller set of open models, a custom filtered dataset, last-token hidden-state pooling, and logistic regression probes instead of the full original experimental setup.

**The resulting probes show that:**

- hidden states strongly encode safety-relevant prompt information,
- this signal changes across layers,
- even simple linear probes can recover it with very high performance.

Taken together, these results make the reproduction successful as a **scoped qualitative replication of the paper’s core probing claim**, while not claiming a full one-to-one quantitative reproduction of the original study.
## Repository Notes

To keep the repository lightweight, the extracted hidden-state feature tensors in `artifacts/features/` are not committed to GitHub. These files are fully reproducible using the provided extraction scripts.

The repository includes:
- source code,
- processed dataset splits,
- probe outputs,
- summary tables,
- final plots.

Raw downloaded sources and intermediate filtered files may also be omitted when they can be rebuilt from the provided pipeline.