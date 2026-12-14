# nadeshiko-hdr

イラスト向けの SDR → HDR（Display P3 / PQ）変換モデルと推論スクリプトです。

![preview](preview.png)

## モデル（v3.0.0）

| バージョン | ファイル名 | SHA-256 |
| :--- | :--- | :--- |
| v3.0.0 | `nadeshiko-hdr-v3.safetensors` | `31775ea989e1df387322f94f01c6b33ece69e9dcbf49c385dc3ef824245a9a05` |

- **アーキテクチャ**: DINOv2-B/14 共有バックボーン＋アンサンブルヘッド＋スペキュラヘッド（単一の `.safetensors` に同梱、Hugging Face からの追加ダウンロード不要）
- **出力**: Display P3 / SMPTE ST 2084（PQ）16-bit PNG、または `avifenc` 経由の ISO 21496-1 Gain Map 付き 10-bit AVIF
- **メモリ効率**: 高解像度画像はストリップ分割で合成するため、CPU 環境でも省メモリで動作します

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p ./models

# Releases からモデルをダウンロード
curl -L -o ./models/nadeshiko-hdr-v3.safetensors https://github.com/EmilyTsum/nadeshiko-hdr/releases/download/v3.0.0/nadeshiko-hdr-v3.safetensors
```

## 実行

Display P3 PQ（16-bit PNG）を出力する場合：

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output_pq.png
```

ISO 21496-1 Gain Map 付き AVIF を出力する場合（Gain Map 対応 `avifenc` が必要です）：

```bash
python3 infer.py \
  --model ./models/nadeshiko-hdr-v3.safetensors \
  --input input.png \
  --output output.avif \
  --avif
```

## ライセンス

Apache License 2.0（詳細は [LICENSE](LICENSE) および [NOTICE](NOTICE) を参照してください）。
