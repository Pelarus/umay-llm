# UMAY · A Turkish language model trained from scratch

[![test](https://github.com/Pelarus/umay-llm/actions/workflows/test.yml/badge.svg)](https://github.com/Pelarus/umay-llm/actions/workflows/test.yml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Pelarus%2Fumay--100m-yellow)](https://huggingface.co/Pelarus/umay-100m)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pelarus/umay-llm/blob/main/notebooks/UMAY_Dene.ipynb)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

**UMAY** is an open, fully reproducible small language model for **Turkish**. Every part of it is built in this repository: the Transformer architecture, a Turkish BPE tokenizer, the data pipeline, the training loop and the evaluation suite. No pretrained foreign weights or borrowed vocabularies are used.

*Türkçe açıklama aşağıda: [Türkçe](#türkçe).*

> **Built with Astra 6.3.** The newly released Astra 6.3 model wrote the model architecture, tokenizer training, data pipeline, training loop and evaluation code in this repository. The published weights come from running that training code on a single Colab GPU. See [Development](#development).

## Built with Astra 6.3

| Part | Written by Astra 6.3 |
|---|---|
| Architecture | `runs/milyar/model.py`: 100M decoder-only Transformer |
| Tokenizer | 29,584-token Turkish BPE, trained from scratch |
| Data pipeline | 1B-token corpus building, deduplication, attribution cards (`runs/milyar/`) |
| Training | `runs/milyar/umay.py`: AdamW, AMP, checkpointing, early stopping, Colab notebook |
| Evaluation | bits/char, knowledge and grammar tests, memorization analysis (`runs/olcut/`, `runs/analiz/`) |

The human maintainer runs the experiments and reviews the results. Claude Code handles tracking and testing.

## Why

Turkish is agglutinative: one word can carry what English expresses in a full phrase (*üniversiteye* = "to the university"). Multilingual tokenizers split such words into many pieces. On the same held-out Turkish text, the GPT-4o tokenizer needs **35% more tokens** and Llama 3 **33% more** than UMAY's tokenizer, even though UMAY's vocabulary is 7× smaller than GPT-4o's ([comparison](runs/olcut/SOZLUK_KARSILASTIRMA.md)). Fewer tokens mean cheaper training, longer effective context and smaller embedding tables. UMAY explores how far a small, Turkish-first model trained on modest hardware (a single Colab GPU) can go, and publishes every step openly.

## Current model: UMAY 100M (v0.6)

| | |
|---|---|
| Parameters | 100M, decoder-only Transformer, tied input/output embeddings |
| Architecture | 8 layers, 14 heads, d_model 896, FFN 3,264, GELU, pre-LayerNorm, context 1,024 |
| Tokenizer | UMAY byte-level BPE, 29,584 tokens, trained from scratch on Turkish |
| Training data | 1,000,000,000 tokens: web (FineWeb-2), Wikipedia, chat/instructions, novels, stories, poetry, fairy tales |
| Compute | One NVIDIA L4 on Google Colab, ~7 h per epoch (~40k tokens/s) |
| First epoch | 65,105 steps, mixed validation loss **3.185**, no train/validation gap |

**Try it:** [Colab notebook](https://colab.research.google.com/github/Pelarus/umay-llm/blob/main/notebooks/UMAY_Dene.ipynb) (no setup needed) · **Weights:** [huggingface.co/Pelarus/umay-100m](https://huggingface.co/Pelarus/umay-100m) (Apache-2.0, safetensors)

```sh
pip install torch tokenizers safetensors huggingface_hub
hf download Pelarus/umay-100m --local-dir umay-100m
cd umay-100m
python uret.py "Türkiye'nin başkenti neresidir?"     # → UMAY: Ankara
```

### Progress across versions

| Version | Model | Tokens seen | Bits/char ↓ | Grammar test ↑ | Knowledge test ↑ |
|---|---|---:|---:|---:|---:|
| v0.1 | 10M, 8,192 BPE, ctx 256 | 6M | 2.378 | 50% | 14% |
| v0.3 | 10M | 41M | 1.710 | 70% | 50% |
| v0.4 | 10M | 626M | 1.407 | 90% | 41% |
| v0.5 | 100M, 29,584 BPE, ctx 1,024 | 168M | 1.239 | 95% | 55% |
| v0.6 | 100M | 1B | evaluation in progress | | |

Bits per character is tokenizer-independent and measured on held-out text that no model saw in training. The grammar test uses 20 Turkish minimal pairs (chance 50%). The knowledge test has 22 four-way questions (chance 25%). Details: [`runs/olcut/ILERLEME.md`](runs/olcut/ILERLEME.md). v0.6 training curves and per-domain losses: [`runs/milyar/SONUCLAR.md`](runs/milyar/SONUCLAR.md).

## Repository layout

```
runs/milyar/        Current 100M model: trainer (umay.py), architecture (model.py), Colab notebook,
                    data pipeline scripts, desktop chat UI (sohbet_100m.py)
runs/milyar/veri/   tokenizer.json, data package manifest (meta.json), source cards and licenses (atif/)
runs/olcut/         Cross-version evaluation: bits/char, knowledge, grammar, chat, tokenizer comparison
runs/analiz/        Training/validation curves, memorization and repetition analysis
runs/hf/            Hugging Face package (uret.py), conversion and upload scripts, Gradio demo app
runs/v04, v05, v06  Earlier stages with their code and result notes
umay.py, model.py   v0.3 (10M) trainer; notebooks/ holds the Colab notebooks
tests/              Data-free tests run in CI on every push
```

Training checkpoints (`*.pt`) and the tokenized corpus (`*.bin`) are not in the repository because of their size and the licenses of the data sources. The corpus is rebuilt locally with the scripts in `runs/milyar/`.

## Training

```sh
pip install -r requirements.txt
cd runs/milyar
python umay.py check                              # verify data package and checkpoint (needs veri/*.bin)
python umay.py smoke --device cpu                 # one training step in a temp dir
python umay.py train --target 65105 --device cuda # one full epoch
```

On Colab, see [`runs/milyar/EGITIM.md`](runs/milyar/EGITIM.md). Training uses AdamW, fp16 AMP, gradient clipping, an inverse-square-root LR schedule, validation every 500 steps and early stopping on a mixed validation score.

## Roadmap

- [ ] Publish the final epoch-1 checkpoint and evaluate it against v0.5 ([#1](https://github.com/Pelarus/umay-llm/issues/1))
- [ ] Repetition penalty and sampling study ([#2](https://github.com/Pelarus/umay-llm/issues/2))
- [ ] Supervised fine-tuning for assistant replies ([#3](https://github.com/Pelarus/umay-llm/issues/3))
- [ ] Larger Turkish knowledge and grammar benchmarks ([#4](https://github.com/Pelarus/umay-llm/issues/4))
- [ ] Continue pre-training for 2–4 epochs with LR cooldown ([#5](https://github.com/Pelarus/umay-llm/issues/5))
- [ ] Niche tools: high-school Turkish history tutor, Old Turkic transliteration helper

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## Data and attribution

Training data comes from openly licensed Turkish sources: Turkish Wikipedia (CC BY-SA 3.0), FineWeb-2 Turkish, Marul-SFT-TR (Ahmet Karakuş, Marul AI), SoAp9035/everyday-conversations-tur, cisimcik/turkish-chat-max-25k, malhajar/OpenOrca-tr, umarigan/tinystories_tr, ezfiez/turkish_novel, denyser/Turkish_Books, beratcmn/turkish-poems-cleaned, umutphp/masallar, ceyyyh/turkce_masallar_extended and three DergiPark articles (CC BY 4.0). Source cards, revisions and license texts are in [`runs/milyar/veri/atif/`](runs/milyar/veri/atif/). The data pipeline is described in [`runs/milyar/README.md`](runs/milyar/README.md).

## Limitations

UMAY is a small base model without instruction tuning. It makes factual errors and can fall into repetition loops. Part of the chat and story data is translated or synthetic. Personal-data and content filters are limited, so outputs may be biased or inappropriate.

## Development

UMAY is a solo open-source project and an end-to-end example of AI-built ML research. The **Astra 6.3** model wrote the code (see [Built with Astra 6.3](#built-with-astra-63) above). The maintainer runs the training jobs, chooses data sources and decides on experiments. Claude Code tracks progress and runs tests and evaluations. Every experiment is reported with its measurement conditions.

## License

Code: [MIT](LICENSE). Model weights: Apache-2.0. Data sources keep their own licenses.

---

## Türkçe

**UMAY**, Türkçe için sıfırdan eğitilen, açık ve tekrarlanabilir küçük bir dil modelidir. Model mimarisini, sözlük eğitimini, veri hattını, eğitim ve ölçüm kodunu yeni çıkan **Astra 6.3** modeli yazdı. Yayınlanan ağırlıklar bu eğitim kodunun tek bir Colab GPU'sunda çalıştırılmasıyla elde edildi. Deneyleri yürütmek ve sonuçları değerlendirmek proje sahibinde, takip ve testler Claude Code'da. Model mimarisi, Türkçe BPE sözlüğü, veri hazırlama hattı, eğitim döngüsü ve ölçüm araçlarının hepsi bu depoda yazıldı. Hazır yabancı model ağırlıkları veya başka bir modelin sözlüğü kullanılmadı.

**Neden?** Türkçe eklemeli bir dildir. Çok dilli sözlükler Türkçe kelimeleri çok parçaya böler. Aynı Türkçe metin GPT-4o sözlüğüyle %35, Llama 3 sözlüğüyle %33 daha fazla token tutar. UMAY'ın sözlüğü ise GPT-4o'nunkinden 7 kat küçüktür.

**Güncel model (v0.6):** 100M parametre, 8 katman, 14 başlık, 896 gizli boyut, 1.024 bağlam ve 29.584 parçalı UMAY BPE sözlüğü. 1 milyar token ile Colab NVIDIA L4 üzerinde yaklaşık 7 saatte tam tur eğitildi. Karma doğrulama kaybı 3,185, ezber açığı yok.

**Dene:** [Colab defteri](https://colab.research.google.com/github/Pelarus/umay-llm/blob/main/notebooks/UMAY_Dene.ipynb) · **Ağırlıklar:** [Pelarus/umay-100m](https://huggingface.co/Pelarus/umay-100m)

- Sonuçlar: [`runs/milyar/SONUCLAR.md`](runs/milyar/SONUCLAR.md) · ölçütler: [`runs/olcut/ILERLEME.md`](runs/olcut/ILERLEME.md)
- Colab ile eğitim: [`runs/milyar/EGITIM.md`](runs/milyar/EGITIM.md) · V0.3 kılavuzu: [`docs/V03_KULLANIM.md`](docs/V03_KULLANIM.md)
- Katkı: [CONTRIBUTING.md](CONTRIBUTING.md) · değişiklikler: [CHANGELOG.md](CHANGELOG.md)

Model küçük bir ön eğitim modelidir, talimat ince ayarı yapılmadı. Olgusal hata yapabilir ve tekrara düşebilir. Kod MIT, ağırlıklar Apache-2.0 lisanslıdır. Veri kaynakları kendi lisanslarına tabidir.
