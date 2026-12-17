# UMAY · Sıfırdan eğitilen Türkçe dil modeli

UMAY, doğal Türkçe sohbet için sıfırdan eğitilen küçük bir dil modelidir. Hazır yabancı model ağırlıkları veya başka bir modelin sözlüğü kullanılmadı. Model mimarisi, BPE sözlüğü (tokenizer), veri hazırlama hattı, eğitim döngüsü ve ölçüm araçları bu depoda yazıldı.

*English summary below.*

## Güncel durum: UMAY 100M (V0.6)

| | |
|---|---|
| Parametre | ~100M, decoder-only Transformer, giriş/çıkış gömmeleri ortak |
| Mimari | 8 katman, 14 başlık, 896 gizli boyut, 3.264 FF, 1.024 bağlam |
| Sözlük | UMAY BPE, 29.584 parça, Türkçe metinle sıfırdan eğitildi |
| Eğitim verisi | 1.000.000.000 token: web, Vikipedi, sohbet/talimat, roman, öykü, şiir, masal |
| Donanım | Google Colab, NVIDIA L4, ~7 saat / tur (~40 bin token/sn) |
| İlk tur sonucu | 65.105 adım, karma doğrulama kaybı **3,185**, eğitim ile doğrulama arasında ezber açığı yok |

**Ağırlıklar:** [huggingface.co/Pelarus/umay-100m](https://huggingface.co/Pelarus/umay-100m) (62.500. adım, Apache-2.0, safetensors)

Ayrıntılı sonuçlar: [`runs/milyar/SONUCLAR.md`](runs/milyar/SONUCLAR.md). Sürümler arası ölçütler: [`runs/olcut/ILERLEME.md`](runs/olcut/ILERLEME.md).

### Gelişim

| Sürüm | Model | Görülen token | Not |
|---|---|---:|---|
| V0.1–V0.3 | 10M, 8.192 BPE, 256 bağlam | 6M → 41M | İlk sözlük ve eğitim döngüsü (kök klasör) |
| V0.4 | 10M | 626M | Genişletilmiş derlem, dil bilgisi testinde %90 |
| V0.5 | 100M, 29.584 BPE, 1.024 bağlam | 168M | Yeni sözlük ve büyük model, dil bilgisi testinde %95 |
| V0.6 | 100M | 1B | 1 milyar tokenlik derlem, sıfırdan tam tur |

## Depo yapısı

```
umay.py, model.py, notebooks/   V0.3 (10M) eğiticisi ve Colab defterleri
runs/milyar/                    Güncel 100M modeli: eğitim (umay.py), mimari (model.py), testler,
                                Colab defteri, veri hazırlama betikleri, sohbet arayüzü
runs/milyar/veri/               tokenizer.json, veri paketi özetleri (meta.json), kaynak atıfları
runs/olcut/                     Sürümler arası ölçüm: bit/karakter, bilgi ve dil bilgisi testleri, sohbet
runs/analiz/                    Eğitim/doğrulama eğrileri, ezber ve tekrar analizi
runs/hf/                        Hugging Face paketi: dönüştürme, yükleme, uret.py
runs/v04, v05, v06/             Önceki aşamaların kodu ve sonuç notları
docs/                           V0.3 kullanım kılavuzu
```

Model ağırlıkları Hugging Face'te. Eğitim kayıtları (`*.pt`) ve tokenlaştırılmış derlem (`*.bin`) boyut ve kaynak lisansları nedeniyle depoda yok.

## Hızlı başlangıç (100M)

Python 3.11 veya 3.12:

```sh
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt     # CUDA için uyumlu torch sürümünü seç
cd runs/milyar
# Aşağıdaki komutlar tokenlaştırılmış veri paketini (veri/*.bin) gerektirir
python test_umay.py                 # veri karıştırma ve eğitim turu testleri
python umay.py check                # veri paketi ve kayıt denetimi
python umay.py smoke --device cpu   # geçici dizinde tek eğitim adımı
python umay.py train --target 65105 --device cuda
python umay.py generate --prompt "Bugün okul nasıl geçti?"
```

Colab için [`runs/milyar/EGITIM.md`](runs/milyar/EGITIM.md) dosyasına bak.

## Veri ve atıf

Derlem açık lisanslı Türkçe kaynaklardan yerel olarak hazırlandı: Türkçe Vikipedi (CC BY-SA 3.0), FineWeb-2 Türkçe, Marul-SFT-TR (Ahmet Karakuş, Marul AI), SoAp9035/everyday-conversations-tur, cisimcik/turkish-chat-max-25k, malhajar/OpenOrca-tr, umarigan/tinystories_tr, ezfiez/turkish_novel, denyser/Turkish_Books, beratcmn/turkish-poems-cleaned, umutphp/masallar, ceyyyh/turkce_masallar_extended ve CC BY 4.0 lisanslı üç DergiPark makalesi. Kaynak kartları, sürümler ve lisans metinleri [`runs/milyar/veri/atif/`](runs/milyar/veri/atif/) klasöründe, derlem ayrıntıları [`runs/milyar/README.md`](runs/milyar/README.md) dosyasında.

Sohbet verisinde sentetik ve çeviri metinler var. Kişisel veri filtreleri sınırlıdır. Model ürettiği içerikte olgusal hata yapabilir.

## Sonraki adımlar

- 2–4 tura devam etmek ve son tura öğrenme oranı soğutması eklemek
- Tekrar cezası ve örnekleme ayarları, ardından asistan yanıtlarına odaklı ince ayar (SFT)
- Niş uygulamalar: lise/YKS düzeyinde Türk tarihi, Göktürkçe→Türkçe çeviri yardımcısı

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Veri kaynakları kendi lisanslarına tabidir.

---

## English summary

**UMAY** is a small Turkish language model trained **from scratch** for natural Turkish conversation. It uses no pretrained foreign weights or borrowed vocabularies. The architecture, the BPE tokenizer, the data pipeline, the training loop and the evaluation suite were all written in this repository.

- **Current model (V0.6):** a ~100M-parameter decoder-only Transformer (8 layers, 14 heads, d=896, 1,024 context) with a custom 29,584-token Turkish BPE vocabulary.
- **Data:** 1B tokens of openly licensed Turkish text: web (FineWeb-2), Wikipedia, chat and instruction data, novels, stories, poetry and fairy tales. Source cards and licenses are in `runs/milyar/veri/atif/`.
- **First epoch:** 65,105 steps on a single Colab L4 GPU (~7 h). The mixed validation loss is 3.185, and the train/validation gap shows no memorization.
- **Evaluation:** tokenizer-independent bits-per-character, a multiple-choice knowledge test, Turkish grammar minimal pairs, chat topic accuracy and n-gram repetition (`runs/olcut/`).
- **Roadmap:** more epochs with LR cooldown, repetition penalty, supervised fine-tuning for assistant replies, and Turkish-specific niche tools (history tutoring, Old Turkic transliteration helper).

Weights are on Hugging Face: https://huggingface.co/Pelarus/umay-100m (Apache-2.0). The tokenized corpus is not included because of its size and the licenses of the data sources. Code is MIT-licensed.
