"""UMAY 100M sohbet demosu (Hugging Face Space, CPU)."""
import sys

import gradio as gr
import torch
from huggingface_hub import snapshot_download

YER = snapshot_download("Pelarus/umay-100m")
sys.path.insert(0, YER)
from model import T  # noqa: E402
from uret import yukle  # noqa: E402

torch.set_num_threads(max(1, torch.get_num_threads()))
MODEL, TOK = yukle("cpu")


def metin_al(icerik):
    if isinstance(icerik, str):
        return icerik
    if isinstance(icerik, list):
        return " ".join(metin_al(p) for p in icerik)
    if isinstance(icerik, dict):
        return str(icerik.get("text", ""))
    return str(icerik or "")


def istem(soru, gecmis, uzunluk):
    ciftler, kullanici = [], None
    for m in gecmis or []:
        rol, icerik = (m.get("role"), metin_al(m.get("content"))) if isinstance(m, dict) else (None, None)
        if rol == "user":
            kullanici = icerik
        elif rol == "assistant" and kullanici is not None:
            ciftler.append((kullanici, icerik))
            kullanici = None
    metin = f"Kullanıcı: {soru}\nUMAY:"
    for s, c in reversed(ciftler):
        yeni = f"Kullanıcı: {s}\nUMAY: {c}\n{metin}"
        if len(TOK.encode(yeni).ids) + uzunluk > T:
            break
        metin = yeni
    return metin


@torch.inference_mode()
def sohbet(soru, gecmis, sicaklik, top_k, uzunluk):
    uzunluk = int(uzunluk)
    ids = TOK.encode(istem(soru, gecmis, uzunluk)).ids[-(T - uzunluk):]
    bas = len(ids)
    for _ in range(uzunluk):
        logits = MODEL(torch.tensor([ids[-T:]]))[0, -1].float()
        d, s = torch.topk(logits, int(top_k))
        yeni = s[torch.multinomial((d / float(sicaklik)).softmax(0), 1)].item()
        if yeni == 0:
            break
        ids.append(yeni)
        cikti = TOK.decode(ids[bas:])
        if "\nKullanıcı:" in cikti:
            break
        yield cikti.strip()
    yield TOK.decode(ids[bas:]).split("\nKullanıcı:")[0].strip()


ACIKLAMA = """**UMAY**, Türkçe için **sıfırdan** eğitilmiş 100M parametreli bir dil modelidir: özgün mimari, özgün 29.584 parçalı BPE sözlüğü, 1 milyar token.
Talimat ince ayarı yapılmamış bir ön eğitim modelidir; olgusal hata ve tekrar görülebilir.
[Kod (GitHub)](https://github.com/Pelarus/umay-llm) · [Ağırlıklar](https://huggingface.co/Pelarus/umay-100m)

*A 100M-parameter Turkish language model trained from scratch (custom tokenizer, 1B tokens). Base model, no instruction tuning.*"""

demo = gr.ChatInterface(
    sohbet,
    title="UMAY 100M · Türkçe dil modeli",
    description=ACIKLAMA,
    examples=[["Türkiye'nin başkenti neresidir?"], ["Bana kısa bir masal anlatır mısın?"],
              ["Yapay zekâ nedir?"], ["İstanbul hakkında bilgi verir misin?"]],
    additional_inputs=[
        gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Sıcaklık"),
        gr.Slider(1, 100, value=40, step=1, label="Top-k"),
        gr.Slider(16, 256, value=160, step=8, label="En fazla token"),
    ],
    additional_inputs_accordion="Örnekleme ayarları",
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
