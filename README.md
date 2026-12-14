# nadeshiko-hdr

イラスト向けの SDR → HDR（Display P3 / PQ）変換モデルと推論スクリプトです。

![preview](preview.png)

## モデル

重みは [Releases](https://github.com/EmilyTsum/nadeshiko-hdr/releases) に置いてあります（最新は v3.0.0）。

- `nadeshiko-hdr-v3.safetensors` — DINOv2-B/14 ベース。必要な重みは全部 1 ファイルに入っているので、追加ダウンロードなしで動きます

## 使い方

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Display P3 / PQ の 16-bit PNG を出す場合：

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output_pq.png
```

Gain Map 付きの AVIF を出したい場合は `--avif` を付けます（Gain Map 対応の `avifenc` が必要）。

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output.avif \
  --avif
```

ライセンスは Apache 2.0 です（詳細は [LICENSE](LICENSE) / [NOTICE](NOTICE)）。
