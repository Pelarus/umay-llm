# Katkı rehberi / Contributing

UMAY'a katkı yapmak istediğin için teşekkürler. Türkçe veya İngilizce yazabilirsin.
*Thanks for your interest. Issues and PRs are welcome in Turkish or English.*

## Temel ilkeler

1. **Sıfırdan eğitim.** UMAY'da hazır yabancı model ağırlıkları veya başka bir modelin sözlüğü kullanılmaz. Model ve UMAY BPE sözlüğü bu projede eğitilir.
2. **Ölçerek ilerle.** Eğitim algoritmasını değiştiren her öneri, eski ve yeni yolu aynı koşullarda karşılaştırmalıdır: aynı adım sayısı, veri, tohum ve doğrulama kümesi. Sonuçları ölçüm koşullarıyla birlikte yaz.
3. **Eğitim ve doğrulama ayrımı.** Doğrulama ve test metinleri (`runs/olcut/`) hiçbir eğitim verisine eklenmez.
4. **Uyumluluk.** Kaydedilmiş ağırlıklarla uyumu bozan mimari değişiklikleri yeni bir sürüm ve deney klasöründe yap.
5. **Veri Git'e girmez.** Ağırlıklar (`*.pt`, `*.safetensors`), tokenlaştırılmış derlem (`*.bin`) ve kişisel veri depoya eklenmez. Yeni veri kaynağı önerirken lisansını ve atıf koşullarını belirt.

## Geliştirme ortamı

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt safetensors
python -m unittest discover -s tests -v
```

`tests/` altındaki testler veri veya ağırlık gerektirmez ve CI'da her push'ta çalışır. `runs/milyar/test_umay.py` ise tam veri paketini gerektirir.

Ağırlıklarla deneme yapmak için:

```sh
hf download Pelarus/umay-100m --local-dir umay-100m
cd umay-100m && python uret.py "Merhaba, nasılsın?"
```

## Nereden başlanır?

[`good first issue`](https://github.com/Pelarus/umay-llm/labels/good%20first%20issue) ve [`help wanted`](https://github.com/Pelarus/umay-llm/labels/help%20wanted) etiketli issue'lara bak. Değerlendirme setleri (Türkçe bilgi ve dil bilgisi soruları), örnekleme ayarları ve belgeler iyi başlangıç noktalarıdır.

## Pull request

- Küçük ve tek konulu PR'lar tercih edilir.
- PR açıklamasında neyin değiştiğini ve nasıl test edildiğini yaz.
- Değerlendirme sonuçları değiştiyse ilgili `SONUCLAR.md` veya `ILERLEME.md` dosyasını güncelle.
