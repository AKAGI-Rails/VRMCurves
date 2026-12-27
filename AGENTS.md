# AGENTS.md

## 仕様と構成

- 開発は主要な部分をPython言語で行う。
- ドキュメントは日本語による。
- 仕様の総則を `docs/specification/spec_00general.md` に示す。
- 設計仕様はMarkdown形式で `docs/specification/` に置き、これを正とする。
- 本体コードは `src/vrmcurves/`、テストは `tests/` に置く。
- 技術的検証（作成した曲線の工学的評価）を行うためのスクリプトを、 `scripts/tech_test/` に置く。

## コマンド（Windows / venv）

- テスト実行：`venv\Scripts\python.exe -m pytest -v`
- 仕様や公開 API を変更した場合は、該当する仕様書と `tests/` もあわせて更新する。

## 不変規約

- **座標系**：スクリーン左手系（`+x` 右、`+y` 下、時計回り `angle > 0`）
- **単位系**：長さ・座標は `mm`、曲率は `1/mm`、角度入力は `deg`
- **例外設計**：例外はPythonの標準例外のみを使用する。

## コーディング規約
### Python

- Google Python Style Guideによる。
- コメントやdocstringでは日本語を使用する。
- 公開プロパティには必ずdocstringを付ける。

### Markdown

- GitHub Flavored Markdown に準ずる。
- インライン数式は、 $`\sqrt{3x-1}+(1+x)^2`$ のようにバッククオートつきの $ で囲む。
    （記述する式に、マークダウン構文と重複する文字が含まれている場合を考慮）
- ブロック数式は $$ で囲む。
- 数式はMathJaxでレンダリングされる。
