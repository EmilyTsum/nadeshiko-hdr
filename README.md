# nadeshiko-hdr

イラスト向け SDR → HDR 変換モデル（Display P3 / PQ、DINOv2-B/14 ベース）

![preview](preview.png)

## 使い方

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

16-bit PNG

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output_pq.png
```

Gain Map 付き AVIF（libavif 1.3 以降の `avifenc` が必要）

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output.avif \
  --avif
```

## ライセンス

Apache 2.0（[LICENSE](LICENSE) / [NOTICE](NOTICE)）
