---
license: apache-2.0
language:
- tr
- en
multilinguality:
- multilingual
annotations_creators:
- machine-generated
language_creators:
- machine-generated
source_datasets:
- original
pretty_name: Turkish Chat SFT v4
size_categories:
- 10K<n<100K
task_categories:
- text-generation
- question-answering
task_ids:
- dialogue-modeling
- open-domain-qa
- language-modeling
tags:
- turkish
- türkçe
- turkish-nlp
- instruction-tuning
- instruction-following
- sft
- fine-tuning
- chat
- chatbot
- conversational
- dialogue
- multi-turn
- llm
- synthetic
- ai-generated
- code
- math
- reasoning
- creative-writing
- tool-calling
- function-calling
- web-search
- trl
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
---

<p align="center">
  <img src="banner.png" alt="Turkish Chat SFT v4" width="100%">
</p>

<p align="center">
  <b>17,082 Turkish dialogues for chat, instruction &amp; tool-calling fine-tuning</b><br>
  <sub>37 categories · single &amp; multi-turn · system prompts · function calling · OpenAI / HF chat format · Apache-2.0</sub>
</p>

---

## Overview

**Turkish Chat SFT v4** is the successor of [Turkish Chat SFT v3](https://huggingface.co/datasets/serhatkagans/turkish-chat-sft-v3), a Turkish conversational dataset for **supervised fine-tuning (SFT)** of chat assistants. It keeps the v3 core (general knowledge, daily life, code, math, writing, education, business, health, language, Turkey-specific topics, logic) and extends it with:

- **Creative writing at scale:** stories, poems, dialogues, constrained writing (exact sentence/word counts), practical copy and rewriting tasks.
- **Tool / function calling:** 763 dialogues with an OpenAI-style `tools` definition; 611 of them contain actual `tool_calls` and `tool` result messages (web search, page reading, weather, exchange rates).
- **Search decisions:** samples that teach the model *when* to search the web (`ARA: <query>`) and when to answer directly.
- **Honesty & calibration:** saying "I don't know" for unverifiable specifics, correcting false premises, admitting and fixing mistakes in multi-turn conversations.
- **System prompts & assistant identity:** 1,687 dialogues start with a `system` message, most of them defining a Turkish assistant persona ("Pusula") with style and identity rules.
- **English replay data:** 1,485 English dialogues to reduce forgetting of English ability during Turkish fine-tuning.

| | |
|---|---|
| **Language** | Turkish (`tr`), plus an English replay subset (`en`, 8.7%) |
| **Dialogues** | 17,082 |
| **Messages** | 44,749 (20,807 user · 21,528 assistant · 1,687 system · 727 tool) |
| **Categories** | 37 |
| **Multi-turn share** | ~12% (2–8 user turns) |
| **Tool-calling dialogues** | 763 with `tools` · 611 with `tool_calls` |
| **Format** | Parquet, chat `messages` (+ optional `tools`) |
| **Split** | `train` |
| **License** | Apache-2.0 |
| **Source** | Synthetic (LLM-generated) + OpenAssistant prompts for the replay subset |

## Quick start

```python
from datasets import load_dataset

ds = load_dataset("serhatkagans/turkish-chat-sft-v4", split="train")
print(ds[0]["messages"])

# Keep a single category
code = ds.filter(lambda x: x["kategori"] == "kod")

# Turkish only (drop the English replay subset)
tr = ds.filter(lambda x: x["kategori"] != "replay")
```

Apply a model's chat template (with tools when present):

```python
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("<MODEL_NAME>")

def to_chat(row):
    msgs = []
    for m in row["messages"]:
        m = {k: v for k, v in m.items() if v is not None and k != "egitme"}
        for c in m.get("tool_calls") or []:
            c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        msgs.append(m)
    tools = json.loads(row["tools"]) if row["tools"] else None
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False)

print(to_chat(ds[0]))
```

The `messages` column works with TRL's `SFTTrainer` and most fine-tuning frameworks (Axolotl, LLaMA-Factory, Unsloth). For tool-calling rows, decode `tools` and `arguments` from JSON as shown above (some chat templates expect `arguments` as a dict, others as a string).

## Data structure

Each row has the following structure (shown as JSON):

```json
{
  "id": "61240630c732",
  "kategori": "gunluk",
  "thinking": false,
  "messages": [
    {"role": "user", "content": "selam nasılsın"},
    {"role": "assistant", "content": "Selam, iyiyim, teşekkür ederim. Sen nasılsın? Bugün sana nasıl yardımcı olabilirim?"}
  ],
  "tools": null
}
```

A tool-calling row:

```json
{
  "kategori": "arac",
  "messages": [
    {"role": "user", "content": "İzmir'de hava sıcaklığı şu an kaç derece?"},
    {"role": "assistant", "content": "", "tool_calls": [
      {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"İzmir\"}"}}
    ]},
    {"role": "tool", "content": "{\"tool\": \"get_weather\", \"result\": {\"temperature\": 24, \"condition\": \"Parçalı Bulutlu\"}}"},
    {"role": "assistant", "content": "İzmir'de şu an hava sıcaklığı 24°C. Durum parçalı bulutlu."}
  ],
  "tools": "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", ...}}]"
}
```

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Unique row identifier |
| `kategori` | `string` | Topic / task category (Turkish for "category") |
| `thinking` | `bool` | Whether the response includes a separate reasoning (thinking) section. Always `false` in this version. |
| `messages` | `list[dict]` | Ordered turns. Each has `role` (`system` / `user` / `assistant` / `tool`) and `content`. Dialogues start with `system` or `user` and always end with `assistant`. |
| `messages[].tool_calls` | `list[dict]` \| `null` | Assistant tool calls in OpenAI format: `id` (may be null), `type`, `function.name`, `function.arguments` (JSON string) |
| `messages[].tool_call_id` | `string` \| `null` | For `tool` messages, the id of the call being answered (null when the call had no id) |
| `messages[].egitme` | `bool` \| `null` | `true` marks an assistant turn that should **not** be trained on ("eğitme" = "don't train"). Used for 12 deliberately wrong answers that the assistant later corrects. Mask these turns from the loss. |
| `tools` | `string` \| `null` | JSON-encoded list of available tools (OpenAI function schema), or null |

## Categories

**Core (carried over and extended from v3)**

| Category | Description | Samples | Share |
|---|---|---:|---:|
| `genel_kultur` | General knowledge: science, history, geography | 983 | 5.8% |
| `gunluk` | Greetings, small talk, daily life and practical questions | 962 | 5.6% |
| `kod` | Programming, debugging, code explanation | 906 | 5.3% |
| `yazma` | Writing and editing emails, messages, petitions and other texts | 888 | 5.2% |
| `matematik` | Arithmetic, algebra, word problems | 871 | 5.1% |
| `egitim` | School subjects, learning and exam preparation | 863 | 5.1% |
| `is_para` | Business, career, personal finance | 822 | 4.8% |
| `dil` | Turkish grammar, spelling, translation and language learning | 799 | 4.7% |
| `saglik` | General health, nutrition and lifestyle | 793 | 4.6% |
| `yaratici` | Stories, poems and creative writing | 769 | 4.5% |
| `turkiye` | Turkey-specific culture, legislation, institutions and everyday topics | 711 | 4.2% |
| `mantik` | Logic puzzles and reasoning | 540 | 3.2% |

**Creative writing (new)**

| Category | Description | Samples | Share |
|---|---|---:|---:|
| `yaratici_diyalog` | Dialogue and scene writing | 816 | 4.8% |
| `yaratici_oyku` | Short stories | 720 | 4.2% |
| `yaratici_duzeltme` | Writing with tone/length constraints and revision | 422 | 2.5% |
| `yaratici_pratik` | Practical creative copy (blurbs, announcements, back-cover text) | 404 | 2.4% |
| `yaratici_kisitli` | Strictly constrained writing (exact sentence / word counts) | 315 | 1.8% |
| `yaratici_siir` | Poetry | 218 | 1.3% |

**Tools, search and decision making (new)**

| Category | Description | Samples | Share |
|---|---|---:|---:|
| `arac` | Function calling: weather, exchange rates, web search, page reading | 279 | 1.6% |
| `v7d_arama` | Answering with web-search tool calls and results | 240 | 1.4% |
| `arama_gercek_arama` | Web-search tool use on real-world queries | 168 | 1.0% |
| `v7d_dogrudan` | Tools available, but the question is answered directly | 52 | 0.3% |
| `arama_gercek_dogrudan` | Real-world queries answered directly without searching | 24 | 0.1% |
| `v7d_karar` | Search decision: output `ARA: <query>` or answer directly | 200 | 1.2% |
| `arama_gercek_karar` | Search decision on real-world queries | 48 | 0.3% |

**Factuality, honesty and style (new)**

| Category | Description | Samples | Share |
|---|---|---:|---:|
| `v7d_olgu` | Factual answers with a persona system prompt | 500 | 2.9% |
| `v7d_bilmiyor` | Admitting uncertainty, correcting false premises | 160 | 0.9% |
| `v7e_bicim` | Formatting and response-length discipline | 300 | 1.8% |
| `v7e_yazma` | Writing tasks under the assistant style rules | 180 | 1.1% |
| `v7e_mantik` | Reasoning under the assistant style rules | 176 | 1.0% |
| `v7e_kod` | Code under the assistant style rules | 120 | 0.7% |
| `v7e_pratik` | Practical, safety-relevant everyday advice | 120 | 0.7% |
| `v7e_aciklama` | Clear explanations | 60 | 0.4% |
| `v7e_durustluk` | Honesty: admitting and correcting mistakes in multi-turn chats | 60 | 0.4% |
| `v7e_yazim` | Turkish spelling and grammar | 60 | 0.4% |
| `v7e_coktur` | Long multi-turn conversations that track user context | 48 | 0.3% |

**English replay**

| Category | Description | Samples | Share |
|---|---|---:|---:|
| `replay` | English general-purpose dialogues (prompts from OpenAssistant) to preserve English ability | 1,485 | 8.7% |

## Statistics

| User turns | Dialogues |
|---|---:|
| 1 | 14,964 |
| 2 | 1,291 |
| 3 | 356 |
| 4 | 248 |
| 5 | 175 |
| 6 | 17 |
| 7 | 24 |
| 8 | 7 |

- Total assistant text per dialogue: mean ~1,530, median ~1,388, max ~10,740 characters
- Tool calls: `web_ara` 494, `web_search` 176, `sayfa_oku` 24, `get_exchange_rate` 18, `get_weather` 15
- Rows with a system prompt: 1,687
- Malformed / unparsable lines: 0

## Changes from v3

- 10,022 → **17,082** dialogues; 12 → **37** categories
- New fields: `id`, `tools`, and per-message `tool_calls`, `tool_call_id`, `egitme`
- New roles: `system` and `tool`
- New skill areas: tool calling, search decisions, honesty/calibration, formatting discipline, expanded creative writing
- English replay subset added; all other categories are Turkish only

## Intended uses

- Supervised fine-tuning of Turkish chat assistants
- Teaching Turkish assistants function calling and when to use web search
- Improving instruction following, honesty and multi-turn dialogue in Turkish
- Category-based evaluation or subset selection

**Out of scope:** This dataset is not a verified source of facts and should not be used directly for medical, legal or financial decisions.

## Dataset creation

The dataset is **synthetic**. User prompts and assistant responses were generated with the help of large language models (LLMs) across the predefined categories. Tool results in tool-calling samples are simulated or captured search snippets and may not reflect current real-world values. The prompts of the `replay` subset come from the [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst2) conversations (Apache-2.0).

## Personal information

Because the data is synthetic, it is not intended to contain personal data about real individuals. Template texts use placeholders such as `[Adınız]` ("[Your name]").

## Limitations, biases and risks

- **Factual errors:** Synthetic responses may contain incorrect or incomplete information. Not every sample has been individually reviewed by a human.
- **Time-sensitive content:** Legislation, tax/rent rates, exchange rates, weather, institution names and dates (including the dates in system prompts) may be outdated or fictional.
- **Assistant identity:** Many system prompts define a specific persona ("Pusula") and identity rules. Remove or replace these system prompts if you train a model with a different identity.
- **Mixed tool naming:** Both Turkish (`web_ara`, `sayfa_oku`) and English (`web_search`, `fetch_url`) tool names are used. Some tool calls have no `id`.
- **Expert domains:** Samples on health (`saglik`), finance (`is_para`) or legal topics are informational only and do not replace professional advice.
- **Bias:** Biases and stylistic habits of the generating models may carry over into the data.
- **No reasoning traces:** This version contains no samples with separate chain-of-thought reasoning.

## License

Released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute the dataset, including commercially, provided the license text and attribution notices are retained.

## Citation

```bibtex
@misc{turkish_chat_sft_v4,
  title        = {Turkish Chat SFT Dataset v4},
  author       = {Serhat Kağan Şahin},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/serhatkagans/turkish-chat-sft-v4}}
}
```

---

<details>
<summary>🇹🇷 <b>Türkçe özet</b></summary>

<br>

**Turkish Chat SFT v4**, [v3](https://huggingface.co/datasets/serhatkagans/turkish-chat-sft-v3) sürümünün devamı olan, Türkçe sohbet asistanlarının ince ayarı (SFT) için hazırlanmış **17.082 diyalogluk** sentetik bir veri setidir. v3'teki 12 temel kategoriye ek olarak genişletilmiş yaratıcı yazarlık, **araç / fonksiyon çağırma** (web arama, sayfa okuma, hava durumu, döviz kuru), ne zaman arama yapılacağına karar verme, dürüstlük ve "bilmiyorum" diyebilme, biçim disiplini ve sistem istemli (system prompt) örnekler içerir. Toplam 37 kategori vardır; diyalogların yaklaşık %12'si çok turludur. İngilizce yeteneğin korunması için 1.485 İngilizce `replay` örneği de eklenmiştir.

Veriler OpenAI / Hugging Face chat formatındadır (`messages`, isteğe bağlı `tools`) ve `load_dataset("serhatkagans/turkish-chat-sft-v4")` ile doğrudan yüklenebilir. `egitme: true` işaretli asistan mesajları bilerek yanlış verilmiş cevaplardır; eğitimde loss'tan çıkarılmalıdır. İçerik büyük dil modelleri yardımıyla üretildiği için olgusal hatalar içerebilir; sağlık, hukuk ve finans konularındaki örnekler profesyonel tavsiye yerine geçmez.

Lisans: Apache-2.0.

</details>
