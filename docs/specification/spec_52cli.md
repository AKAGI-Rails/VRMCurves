# CLI - コマンドラインインターフェース

## 概要

本仕様は [spec_51pythonapi.md](spec_51pythonapi.md) で定義された Python API の薄いラッパーとしての CLI 仕様を定める。座標系・単位系は [spec_00general.md](spec_00general.md) に準拠する。

- サブコマンドで円曲線、緩和曲線が切り替えられる
- 結果は標準出力に印字する。もし結果がファイルに欲しいユーザーは、リダイレクトする。
- 基準半径からの複線間隔のリスト（省略可）が与えられたら、一度に計算してその結果を印字する。

---

## 起動方法

モジュールとして実行する。

```text
python -m vrmcurves <subcommand> [options]
```

※ 将来的に `pyproject.toml` の `[project.scripts]` により `vrmcurves` コマンドとして直接呼び出せるようにする場合も、エントリポイントは `vrmcurves.__main__:main` に統一する。

### 共通オプション

| オプション | 説明 |
| --- | --- |
| `-h`, `--help` | ヘルプメッセージを表示して終了 |
| `--version` | パッケージバージョン（`vrmcurves.__version__`）を表示して終了 |

---

## サブコマンド

オプション名（`-R` / `--radius`、`-a` / `--angle`、`-D` / `--offsets`）は [scripts/tech_test](../../scripts/tech_test) の評価スクリプトと共通とする。ただし、CLI 本体では誤操作防止のため半径と交角を必須入力とし、必須依存に含まれない `matplotlib` による描画オプション（`--no-plot` / `--save-fig` 等）は持たない。

### 1. `circle`（円曲線）

`vrmcurves.circular_curve()` を呼び出し、円曲線近似の制御点を出力する。

| オプション | 必須 | 型 | 説明 |
| --- | --- | --- | --- |
| `-R`, `--radius` | 必須 | `float` | 基準曲線半径 $`R`$ [mm]（$`R > 0`$） |
| `-a`, `--angle` | 必須 | `float` | 交角 $`\theta`$ [deg]（$`0^\circ < \theta < 180^\circ`$） |
| `-D`, `--offsets` | 任意 | `float` 複数 | 複線間隔（オフセット距離 $`D`$ [mm]、スペース区切りで複数指定可、$`D > 0`$ 外線 / $`D < 0`$ 内線）。省略時は基準曲線のみ計算する |
| `--json` | 任意 | フラグ | JSON 形式で出力する（`--offsets` 省略時は `CircularCurveResult.to_dict()`、指定時は `{"base": ..., "offsets": [{"offset": D, ...}, ...]}`） |

### 2. `trans`（緩和曲線）

`vrmcurves.transition_curve_set()` を呼び出し、単線または複線オフセット緩和曲線の制御点を出力する。

| オプション | 必須 | 型 | 説明 |
| --- | --- | --- | --- |
| `-R`, `--radius` | 必須 | `float` | 基準曲線半径 $`R`$ [mm]（$`R > 0`$） |
| `-a`, `--angle` | 必須 | `float` | 交角 $`\theta`$ [deg]（$`0^\circ < \theta < 90^\circ`$） |
| `-D`, `--offsets` | 任意 | `float` 複数 | 複線間隔（オフセット距離 $`D`$ [mm]、スペース区切りで複数指定可、$`D > 0`$ 外線 / $`D < 0`$ 内線）。省略時は基準曲線のみ計算する |
| `--json` | 任意 | フラグ | `TransitionCurveSet.to_dict()` の結果を JSON 形式で出力する |

---

## 出力仕様

### 標準テキスト出力（既定）

[scripts/tech_test](../../scripts/tech_test) の標準出力フォーマットと共通の形式で標準出力へ印字する。

* **`circle`**：
  * 入力条件（`R`, `angle`）、理論円弧長（`arc_exact`）、ベジエ弧長（`arc_bezier`）
  * 制御点 `P0`〜`P3` の座標 `[mm]`
  * `--offsets` 指定時は、各 $`D`$ について目標半径 `R + D`、弧長、および相対制御点 `P0`〜`P3` の座標 `[mm]` を続けて出力する
* **`trans`**：
  * **第1段階（基準緩和曲線）**：主要評価指標（`arc_length`, `cost`, `k(0)`, `k_min`, `R_end`, `max|Cd~|`）、入口側制御点 `[Entry] P0..P3`、出口側制御点 `[Exit] P4..P7`、および `warnings`（存在する場合 `[WARN]` として出力）
  * **第2段階（`--offsets` 指定時のみ）**：指定された各 $`D`$ について、目標半径 `R + D`、主要評価指標（`arc_length`, `e_geom(max/rms)`, `max|dt|`, `R_end`, `k(0)`, `k_min`, `max|Cd~|`）、入口側相対制御点 `[Entry] dq0..dq3`、出口側制御点 `[Exit] P4..P7`、および `warnings`

### JSON 出力（`--json` 指定時）

スクリプトや他ツールとの連携向けに、`to_dict()` が返す辞書を `json.dumps(..., indent=2, ensure_ascii=False)` で標準出力に印字する。

---

## エラーハンドリングと終了コード

| 終了コード | 条件 | 出力先 |
| ---: | --- | --- |
| `0` | 正常終了（`warnings` が存在する場合も含む） | 結果を `stdout` に出力 |
| `1` | `ValueError`（入力範囲外等）または `RuntimeError`（最適化未収束・カスプ等） | スタックトレースは出さず、エラーメッセージを `stderr` に出力 |
| `2` | コマンドライン引数の構文・必須引数不足エラー（`argparse` 標準） | エラーメッセージを `stderr` に出力 |

---

## 実行例

```bash
# 円曲線 (R=495 mm, angle=45 deg)
python -m vrmcurves circle -R 495 -a 45

# 複線円曲線 (基準 R=495 mm, angle=45 deg, 内外線一括)
python -m vrmcurves circle -R 495 -a 45 -D -34 34

# 単線緩和曲線 (R=495 mm, angle=15 deg)
python -m vrmcurves trans -R 495 -a 15

# 複線緩和曲線 (基準 R=835 mm, angle=15 deg, 内外線・3線分一括)
python -m vrmcurves trans -R 835 -a 15 -D -34 34 68

# 結果をファイルへ保存（リダイレクト）
python -m vrmcurves trans -R 835 -a 15 -D -34 34 > result.txt

# JSON 形式で出力
python -m vrmcurves trans -R 835 -a 15 -D -34 34 --json
```

---

## 実装方針（`__main__.py`）

* コア API（`circular_curve`, `transition_curve_set`）のみを呼び出す薄いラッパーとして実装する。
* ユニットテストから直接呼び出して引数パース・標準出力・終了コードを検証できるよう、`main(argv: Sequence[str] | None = None) -> int` の形式でエントリポイント関数を定義し、`if __name__ == "__main__": raise SystemExit(main())` で実行する。

