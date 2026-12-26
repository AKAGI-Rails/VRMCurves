# AGENTS.md

## 仕様と構成

- 仕様の総則を `docs/specification/spec_00general.md` に示す。
- 設計仕様は `docs/specification/` を正とする。
- 本体コードは `src/vrmcurves/`、テストは `tests/` に置く。
- 技術的検証（作成した曲線の工学的評価）を行うためのスクリプトを、 `scripts/tech_test/` に置く。
- `scripts/prototypes/` はプロジェクト初期段階の検証用であり、本体コードから参照しない。

## コマンド（Windows / venv）

- テスト実行：`venv\Scripts\python.exe -m pytest -v`
- 仕様や公開 API を変更した場合は、該当する仕様書と `tests/` もあわせて更新する。

## 不変規約

- **座標系**：スクリーン左手系（`+x` 右、`+y` 下、時計回り `angle > 0`）
- **単位系**：長さ・座標は `mm`、曲率は `1/mm`、角度入力は `deg`
- **例外設計**：例外はPythonの標準例外のみを使用する。
