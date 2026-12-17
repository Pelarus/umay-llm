---
dataset_info:
  features:
  - name: text
    dtype: string
  splits:
  - name: train
    num_bytes: 1855482228
    num_examples: 1898381
  download_size: 978959855
  dataset_size: 1855482228
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
language:
- tr
---


Dataset copied from: https://huggingface.co/datasets/roneneldan/TinyStories

Translated Turkish Language and deduplicated and end up with 1.8M high quality story data.
This data can be used for pre-training purpose.