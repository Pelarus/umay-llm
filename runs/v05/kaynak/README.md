---
license: cc-by-3.0
language:
- tr
task_categories:
- automatic-speech-recognition
pretty_name: YODAS Turkish Whisper pseudo-labels
size_categories:
- 100K<n<1M
source_datasets:
- espnet/yodas
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
  - split: test
    path: data/test.parquet
---

# YODAS Turkish Whisper pseudo-labels

Whisper large-v3-turbo transcripts for 3,264 hours of Turkish YouTube audio from
[espnet/yodas](https://huggingface.co/datasets/espnet/yodas) (subsets `tr000`, user-uploaded captions, and
`tr100`, YouTube auto captions), scored against the original captions and filtered for ASR training.

**Labels only.** Audio is not re-hosted: every row points at YODAS segments, and
`reconstruct_windows.py` rebuilds the audio of any window from espnet/yodas.

These are machine-generated labels with no human review. They carry Whisper's biases (skipped or
paraphrased words, numbers written out, hallucinations on music or silence) wherever the filters below
missed them.

## Contents

535k windows. Every window labelled is included, the rejected ones too, so you can choose your own
thresholds. 1,582 hours have `decision == "keep"`.

| subset | labelled | kept | kept share |
|---|---|---|---|
| tr000 (user captions) | 611.6 h | 429.9 h | 70 % |
| tr100 (auto captions) | 2,652.2 h | 1,152.0 h | 43 % |

Hours by decision (all splits):

| decision | tr000 | tr100 | meaning |
|---|---|---|---|
| keep | 429.9 | 1,152.0 | passed every filter |
| disagree | 87.4 | 981.9 | normalized CER(caption, Whisper) above the threshold |
| rate | 24.9 | 291.0 | outside 4-25 characters per second |
| repeat | 32.2 | 112.9 | repetitive output (zlib ratio) |
| blocklist | 17.2 | 80.4 | stock hallucination ("altyazı m.k.", "izlediğiniz için teşekkür ederim", ...) |
| confidence | 12.6 | 30.9 | `no_speech_prob` > 0.5 or `avg_logprob` < -1.0 |
| heldout | 6.8 | 0.6 | shares an 8-gram with a test/dev sentence of FLEURS, Common Voice, ISSAI, Khan, MediaSpeech |
| text | 0.5 | 2.5 | empty, or characters outside the Turkish alphabet after normalization |

## Splits

Held out **by video** (md5 of the video id mod 50): bucket 0 is `test`, bucket 1 is `validation`, the rest
is `train`. No video appears in two splits. Kept hours: train 1,526.8 h, validation 22.9 h, test 32.2 h.

## How the windows were built

YODAS segments are short (mean 4.2 s in tr000, 2.9 s in tr100). Consecutive segments of one video
(gap ≤ 1 s, filled with silence) are joined into windows of at most 28 s, with a 1 s minimum, and each
window is one Whisper input. The caption of a window is its segments' captions joined.

Whisper large-v3-turbo ran with ctranslate2 in fp16, greedy decoding, `language="tr"`.

## Columns

| column | |
|---|---|
| `window_id` | `<first_segment_id>-w<num_segments>` |
| `subset`, `shard` | the YODAS file the segments come from (`data/<subset>/audio/<shard>.tar.gz`) |
| `video_id` | YouTube video id |
| `first_segment_id` | YODAS segment id `<video>-<idx>-<start cs>-<end cs>` |
| `num_segments` | consecutive segments in the window |
| `start` | start of the first segment in the video, seconds |
| `duration` | window length in seconds, including the silence filled into gaps |
| `decision` | `keep` or the first filter that rejected it (see above) |
| `cer` | character error rate between `caption_norm` and `whisper_norm` (can exceed 1) |
| `avg_logprob`, `no_speech_prob` | Whisper confidence |
| `whisper_text` | Whisper output as decoded (cased, punctuated) |
| `whisper_norm` | normalized label: lowercase Turkish, no punctuation, numbers as words |
| `caption_text`, `caption_norm` | the YODAS caption, raw and normalized |

The CER thresholds are 0.20 for tr000 and 0.15 for tr100. User captions paraphrase more than YouTube's
own ASR does.

## Rebuilding audio

```bash
pip install huggingface_hub soundfile numpy pyarrow
python reconstruct_windows.py --split train --subset tr000 --shard 00000001 --decision keep --out wavs/
```

The script downloads one YODAS shard (about 10 h of audio) and writes one 16 kHz WAV per window.

## License and attribution

Derived from [espnet/yodas](https://huggingface.co/datasets/espnet/yodas) (CC BY 3.0). Please cite YODAS:

```bibtex
@inproceedings{li2023yodas,
  title={Yodas: Youtube-Oriented Dataset for Audio and Speech},
  author={Li, Xinjian and Takamichi, Shinnosuke and Saeki, Takaaki and Chen, William and Shiota, Sayaka and Watanabe, Shinji},
  booktitle={2023 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)},
  year={2023}
}
```

The transcripts were produced with [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT).
Built for the SEDA Turkish streaming speech recognition models.
