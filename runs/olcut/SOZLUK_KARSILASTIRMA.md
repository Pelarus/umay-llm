# UMAY sözlüğü ve büyük dil modelleri

`runs/olcut/sozluk_kiyas.py` üretir. Aynı Türkçe test metinleri (`metinler.jsonl`, alan başına 40 belge, hiçbir
UMAY sözlüğünün eğitiminde yok). Yabancı sözlükler yalnızca ölçüm için indirildi, UMAY eğitiminde kullanılmaz.
Özel tokenlar (BOS, CLS) sayılmaz. Karakter/token yüksekse Türkçe metin daha az parçayla yazılır.

## Verimlilik (yüksekten düşüğe)

| Sözlük | Tür | Boyut | Karakter/token | Vikipedi | Web | Sohbet | YouTube | Token/kelime | Tek parça kelime | UMAY yeni'ye göre token | 100M UMAY'da tablo parametresi |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Türkçe GPT-2 (Cosmos) | YTÜ, Türkçe | 50.257 | 4,81 | 4,37 | 5,10 | 4,57 | 5,29 | 1,23 | %81 | %-5 | 45M |
| BERTurk | Türkçe, WordPiece | 32.000 | 4,76 | 4,47 | 4,94 | 4,61 | 5,07 | 1,30 | %77 | %-4 | 29M |
| **UMAY yeni** | V0.5, Türkçe | 29.584 | **4,58** | 4,33 | 4,55 | 4,43 | 5,04 | 1,32 | %75 | %+0 | 27M |
| Gemma 3 | Google, çok dilli | 262.145 | 3,48 | 3,25 | 3,53 | 3,37 | 3,81 | 1,83 | %46 | %+31 | 235M |
| **UMAY eski** | V0.1–V0.4, Türkçe | 8.192 | **3,47** | 3,51 | 3,56 | 3,22 | 3,69 | 1,80 | %49 | %+32 | 7M |
| Llama 3 | Meta, çok dilli | 128.256 | 3,44 | 3,31 | 3,50 | 3,32 | 3,65 | 1,89 | %47 | %+33 | 115M |
| GPT-4o (o200k) | OpenAI, çok dilli | 200.000 | 3,40 | 3,28 | 3,47 | 3,29 | 3,58 | 1,92 | %41 | %+35 | 179M |
| Qwen 2.5 | Alibaba, çok dilli | 151.665 | 2,94 | 2,83 | 2,99 | 2,87 | 3,08 | 2,24 | %34 | %+56 | 136M |
| Whisper | OpenAI konuşma tanıma, çok dilli | 51.866 | 2,92 | 2,75 | 2,84 | 2,84 | 3,28 | 2,19 | %36 | %+57 | 46M |
| GPT-4 (cl100k) | OpenAI, çok dilli | 100.263 | 2,56 | 2,56 | 2,57 | 2,50 | 2,64 | 2,60 | %23 | %+78 | 90M |

"UMAY yeni'ye göre token": aynı metin o sözlükle yüzde kaç fazla (+) ya da az (−) token tutar.
"Tablo parametresi": sözlük × 896 (UMAY 100M gizli boyutu). Tüm UMAY 100M modeli 100M parametredir.

## Örnek bölünmeler

| Kelime | Türkçe GPT-2 (Cosmos) | BERTurk | UMAY yeni | Gemma 3 | UMAY eski | Llama 3 | GPT-4o (o200k) | Qwen 2.5 | Whisper | GPT-4 (cl100k) |
|---|---|---|---|---|---|---|---|---|---|---|
| gidiyorum | gidiyorum | gidiyorum | gidiyorum | gid·iyorum | gid·iy·orum | g·idi·y·orum | gid·iyorum | g·idi·y·orum | g·idi·yorum | g·idi·y·orum |
| üniversiteye | üniversiteye | üniversiteye | üniversiteye | ünivers·ite·ye | üniversit·eye | ün·iversite·ye | ün·ivers·ite·ye | üniversite·ye | ü·n·ivers·ite·ye | ü·n·ivers·ite·ye |
| arkadaşlarımla | arkadaşlarımla | arkadaşlarım·la | arkadaşlarım·la | arkadaş·ları·mla | arkadaş·ları·m·la | arkadaş·ları·ml·a | arkadaş·ları·mla | arkadaş·ları·ml·a | arkadaşlar·ım·la | ark·ada·ş·ları·ml·a |
| öğretmenlerimizden | öğretmen·lerimizden | öğretmenleri·mi·z·den | öğretmen·lerimizden | öğretmen·lerimiz·den | öğretmen·ler·imiz·den | öğretmen·lerimiz·den | öğret·men·ler·imiz·den | öğretmen·ler·im·iz·den | öğ·ret·men·ler·imiz·den | ö·ğ·ret·men·ler·im·iz·den |
| dirençlerin | direnç·lerin | direnç·lerin | direnç·lerin | diren·ç·lerin | diren·ç·lerin | diren·ç·lerin | diren·ç·lerin | dire·nç·ler·in | dire·n·ç·lerin | dire·n·ç·ler·in |
| fotosentez | f·otos·entez | foto·sen·tez | fotosentez | fotos·ente·z | fot·os·ent·ez | fotos·ente·z | fotos·ente·z | fotos·ente·z | fotos·ente·z | fotos·ente·z |
| geliyorsunuz | geliyor·sunuz | geliyor·sunuz | geliyor·sunuz | gel·iy·orsunuz | gel·iyor·sun·uz | g·eli·y·ors·unuz | gel·iyors·unuz | geli·y·ors·un·uz | gel·iyorsun·uz | g·eli·y·ors·un·uz |
| anlayamadım | anlayamadım | anlaya·madım | anlayamadım | anlay·amad·ım | anlay·am·ad·ım | anlay·am·ad·ım | anlay·amad·ım | an·lay·am·ad·ım | an·lay·am·adım | an·lay·am·ad·ım |
| Merhaba arkadaşlar | Merhaba·arkadaşlar | Merhaba·arkadaşlar | Merhaba·arkadaşlar | Mer·haba·arkadaşlar | Mer·h·aba·arkadaş·lar | Mer·hab·a·arkadaş·lar | Mer·haba·arkadaş·lar | Mer·hab·a·arkadaş·lar | Mer·haba·arkadaşlar | Mer·hab·a·ark·ada·ş·lar |

## Yorum (2026-12-15)

- UMAY yeni, Türkçe metinde büyük çok dilli sözlüklerin hepsinden verimli: GPT-4o ve Llama 3'e göre ~%25, GPT-4'e
  göre ~%44 daha az token (aynı metin onlarda %33–78 daha fazla token tutuyor). Çok dilli sözlüklerde Türkçe,
  yüz binlerce parçanın küçük bir payını alıyor; "Merhaba" gibi sık kelimeler bile 2–3 parçaya bölünüyor.
- UMAY eski (8.192) bile sözlüğü 16–32 kat büyük Gemma 3, Llama 3 ve GPT-4o ile aynı düzeyde.
  Türkçeye özel küçük bir sözlük, büyük çok dilli sözlüklerin Türkçe verimini yakalıyor.
- Türkçeye özel sözlükler arasında UMAY yeni üçüncü: Cosmos GPT-2 (50.257) %5, BERTurk (32.000) %4 daha verimli.
  Cosmos'un 1,7 kat büyük sözlüğü küçük bir kazanç getiriyor. BERTurk boşlukları kodlamaz, metni birebir geri
  üretemez; üretici model için doğrudan kıyaslanamaz, bu yüzden sonucu biraz iyimser görünür.
- 100M model için sözlük boyutu kritik: aynı gizli boyutta Gemma 3 sözlüğü tek başına 235M, GPT-4o 179M parametre
  tutardı, yani tüm UMAY'dan büyük olurdu. UMAY yeninin 27M'lik tablosu küçük model için dengeli.
- Bölünme kalitesi: UMAY yeni sık kelimeleri bütün ("gidiyorum", "fotosentez", "anlayamadım") ya da kök + ek
  sınırında ("direnç·lerin", "geliyor·sunuz") bölüyor. Çok dilli sözlükler "dire·n·ç", "g·eli·y·ors·un·uz" gibi
  anlamsız kesimler yapıyor.
- Sonuç: Sözlük şu anki darboğaz değil. Kalan ~%5 fark için 50 bin parçaya çıkmak hem yeniden eğitim hem 18M ek
  tablo parametresi ister; kazanç bunu karşılamaz. Öncelik yine veri miktarı.
