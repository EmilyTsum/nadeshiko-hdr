# nadeshiko-hdr

イラスト向け SDR → HDR 変換モデル（Display P3 / PQ）

![preview](preview.png)

## モデル

- `nadeshiko-hdr-v3.safetensors`
  DINOv2-B/14 ベース、1 ファイル完結

## 使い方

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Display P3 / PQ 16-bit PNG

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output_pq.png
```

Gain Map 付き AVIF（要 Gain Map 対応 `avifenc`）

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output.avif \
  --avif
```

Apache 2.0（[LICENSE](LICENSE) / [NOTICE](NOTICE)）
