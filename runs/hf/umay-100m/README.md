---
license: apache-2.0
language:
- tr
library_name: pytorch
pipeline_tag: text-generation
tags:
- turkish
- from-scratch
- causal-lm
- small-language-model
---

# UMAY 100M: sıfırdan eğitilen Türkçe dil modeli

UMAY, doğal Türkçe sohbet için **sıfırdan** eğitilen küçük bir dil modelidir. Önceden eğitilmiş yabancı ağırlıklar veya başka bir modelin sözlüğü kullanılmadı. Mimari, 29.584 parçalı BPE sözlüğü ve eğitim döngüsü bu proje için yazıldı.

Mimariyi, sözlük eğitimini, veri hattını ve eğitim kodunu **Astra 6.3** modeli yazdı. Bu ağırlıklar o eğitim kodunun Colab üzerinde çalıştırılmasıyla elde edildi.

Kod ve eğitim süreci: **https://github.com/Pelarus/umay-llm**

*English summary at the end.*

## Model

| | |
|---|---|
| Parametre | 100.000.000 (giriş ve çıkış gömmeleri ortak) |
| Mimari | Decoder-only Transformer: 8 katman, 14 başlık, 896 gizli boyut, 3.264 FF, GELU, pre-LayerNorm, öğrenilen konum gömmesi |
| Bağlam | 1.024 token |
| Sözlük | UMAY BPE, 29.584 parça, Türkçe metinle sıfırdan eğitildi. Belge sonu = 0 |
| Kayıt | V0.6, **62.500. adım** (960M token, ilk turun %96'sı) |
| Biçim | `model.safetensors` (fp32, 400 MB), yalnız ağırlıklar |

Bu kayıt ilk turun ara kaydıdır. Tur 65.105. adımda tamamlandı (karma kayıp 3,185). Son kayıt daha sonra bu depoya eklenecek.

## Kullanım

Model Hugging Face `transformers` sınıflarını kullanmaz. Paketteki `model.py` ve `uret.py` dosyaları yeterlidir.

```sh
pip install torch tokenizers safetensors huggingface_hub
hf download Pelarus/umay-100m --local-dir umay-100m
cd umay-100m
python uret.py "Türkiye'nin başkenti neresidir?"
python uret.py --metin "Bir varmış bir yokmuş,"
```

Python içinden:

```python
from uret import yukle, uret
model, tok = yukle("cpu")  # veya "cuda"
print(uret(model, tok, "Kullanıcı: Merhaba, nasılsın?\nUMAY:", tohum=1))
```

Sohbet biçimi `Kullanıcı: ...\nUMAY:` şeklindedir. Varsayılan örnekleme sıcaklık 0,8 ve top-k 40'tır.

## Eğitim

- **Veri:** 1.000.000.000 eğitim tokenı, 4,8M doğrulama tokenı. Yaklaşık dağılım: web %41 (FineWeb-2 Türkçe), sohbet ve talimat %20, bilgi metinleri %19 (Vikipedi, DergiPark), roman %13, öykü %7, masal, şiir ve deneme toplamı %1'in altında.
- **Donanım:** Google Colab, tek NVIDIA L4. Turda 2,61 adım/sn, yaklaşık 40 bin token/sn, tam tur yaklaşık 7 saat.
- **Ayarlar:** Her adımda 15 × 1.024 token. AdamW, fp16 AMP, gradyan kırpma, ters karekök öğrenme oranı. Her 500 adımda doğrulama.

### Doğrulama kaybı (62.500. adım, nat/token)

| Vikipedi | Eski Vikipedi | Sohbet | Ek sohbet | Yeni sohbet | Ek metin | **Karma** |
|---:|---:|---:|---:|---:|---:|---:|
| 3,176 | 3,304 | 2,989 | 2,914 | 2,424 | 3,718 | **3,196** |

Eğitim kaybı (3,24) doğrulamaya yakın, ezber belirtisi yok. Sohbet örneklerinde 4-gram tekrar oranı %15,4.

## Veri kaynakları

Türkçe Vikipedi (CC BY-SA 3.0) · FineWeb-2 tur_Latn · Marul-SFT-TR (Ahmet Karakuş, Marul AI) · SoAp9035/everyday-conversations-tur · cisimcik/turkish-chat-max-25k · malhajar/OpenOrca-tr · umarigan/tinystories_tr · ezfiez/turkish_novel · denyser/Turkish_Books · beratcmn/turkish-poems-cleaned · umutphp/masallar · ceyyyh/turkce_masallar_extended · üç DergiPark makalesi (CC BY 4.0).

Ayrıntılı kaynak kartları ve lisans metinleri GitHub deposunda (`runs/milyar/veri/atif/`). Ağırlıklar Apache-2.0 ile yayınlanır. Kaynakların atıf koşulları geçerliliğini korur.

## Sınırlamalar

- Küçük bir ön eğitim modelidir, talimat ince ayarı (SFT) yapılmadı. Olgusal hatalar sık görülür ve yanıtlar döngüye girebilir.
- Verinin önemli bir kısmı çeviri veya sentetiktir. Örneğin TinyStories çevirileri yüzünden masallarda "Lily" gibi İngilizce adlar çıkabilir.
- Roman kaynaklarından biri yetişkin içeriği etiketi taşır. Anahtar kelime filtreleri güvenli içerik garantisi vermez. Kişisel veri filtreleri sınırlıdır.
- Önyargılı, yanlış veya uygunsuz metin üretebilir. Üretilen içerik doğrulanmadan kullanılmamalıdır.

---

## English summary

**UMAY 100M** is a ~100M-parameter decoder-only Transformer for Turkish, trained **from scratch** with no pretrained weights and a custom 29,584-token Turkish BPE tokenizer. The architecture, tokenizer training, data pipeline and training code were written by the **Astra 6.3** model; these weights come from running that code. This checkpoint is from step 62,500 (960M tokens) of a 1B-token first epoch on a single Colab L4 GPU. Its mixed validation loss is 3.196 nats/token. It is a base model without instruction tuning and is prone to factual errors and repetition. Usage: `python uret.py "your question"`; see the code at https://github.com/Pelarus/umay-llm.
