---
title: UMAY 100M Türkçe Sohbet
emoji: 🐺
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
models:
  - Pelarus/umay-100m
short_description: Turkish LM trained from scratch (100M, custom BPE)
---

# UMAY 100M · Türkçe sohbet demosu

Türkçe için sıfırdan eğitilen 100M parametreli UMAY modelinin tarayıcı demosu. Ağırlıkları Hugging Face'ten indirir, CPU'da çalışır.

```sh
pip install gradio -r requirements.txt
python app.py        # http://127.0.0.1:7860
```

- Kod: https://github.com/Pelarus/umay-llm
- Ağırlıklar ve model kartı: https://huggingface.co/Pelarus/umay-100m
