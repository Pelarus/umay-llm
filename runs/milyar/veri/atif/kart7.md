---
dataset_info:
  features:
  - name: id
    dtype: string
  - name: system_prompt
    dtype: string
  - name: question
    dtype: string
  - name: response
    dtype: string
  - name: system_prompt-turkish
    dtype: string
  - name: question-turkish
    dtype: string
  - name: response-turkish
    dtype: string
  splits:
  - name: train
    num_bytes: 8500889145
    num_examples: 2352811
  download_size: 4792916697
  dataset_size: 8500889145
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
size_categories:
- 1M<n<10M
license: mit
task_categories:
- text-classification
- token-classification
- table-question-answering
- question-answering
- zero-shot-classification
- summarization
- feature-extraction
- text-generation
- text2text-generation
language:
- tr
---
# Dataset Card for "OpenOrca-tr"

This Dataset is part of a series of datasets aimed at advancing Turkish LLM Developments by establishing rigid Turkish dataset collection to enhance the performance of LLM's Produced in the Turkish Language.
malhajar/orca-tr is a translated version of the  [`OpenOrca`]( https://huggingface.co/datasets/Open-Orca/OpenOrca) and is the first ever SFT dataset in the Turkish Language with more than 2M entries! 

**Translated by:** [`Mohamad Alhajar`](https://www.linkedin.com/in/muhammet-alhajar/) 

# Dataset Summary

The OpenOrca dataset is a collection of augmented [FLAN Collection data](https://arxiv.org/abs/2301.13688).
Currently ~1M GPT-4 completions, and ~3.2M GPT-3.5 completions.
It is tabularized in alignment with the distributions presented in the ORCA paper and currently represents a partial completion of the full intended dataset, with ongoing generation to expand its scope.
The data is primarily used for training and evaluation in the field of natural language processing.

### Usage

To load the dataset, run:

```python
from datasets import load_dataset

ds = load_dataset("malhajar/OpenOrca-tr")
```

<a name="languages"></a>

# Languages

The language of the data is primarily Turkish.

<a name="dataset-structure"></a>

`# Citation

```bibtex
@misc{OpenOrca,
  title = {OpenOrca: An Open Dataset of GPT Augmented FLAN Reasoning Traces},
  author = {Wing Lian and Bleys Goodson and Eugene Pentland and Austin Cook and Chanvichet Vong and "Teknium"},
  year = {2023},
  publisher = {HuggingFace},
  journal = {HuggingFace repository},
  howpublished = {\url{https://https://huggingface.co/Open-Orca/OpenOrca}},
}
```