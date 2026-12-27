# Python API 仕様（案）

本仕様は、`vrmcurves` パッケージが提供する Python API の設計を定義する。
座標系・単位系は [spec_00general.md](spec_00general.md)、単線緩和曲線は [spec_30trans.md](spec_30trans.md)、複線緩和曲線は [spec_31trans_parallel.md](spec_31trans_parallel.md) に準拠する。

---

## 1. 設計方針

1. **純粋関数 + イミュータブルな結果型**
   - 計算は関数ベースで提供し、結果は `@dataclass(frozen=True)` で返す。
   - インスタンスの状態不整合（未計算・`NaN` 残存など）を防ぎ、CLI / GUI / Web アプリ / テストから安全に呼び出せるようにする。
2. **規約の一貫性**
   - 長さ・座標・曲率の内部単位はすべて **`mm` / `1/mm`** に統一する。
   - 外部入力の角度は **`deg`** に統一する（内部計算のみ `rad`）。引数・フィールド名は `angle` とする。
   - 座標系はスクリーン左手系（`+x` 右、`+y` 下、時計回り `angle > 0`）。
   - オフセット距離 $`D`$ は $`D > 0`$ が外線（目標半径 $`R + D`$）、$`D < 0`$ が内線（目標半径 $`R + D`$）。
3. **軽量なコア依存と標準例外**
   - コア API は `numpy` のみに依存する（`scipy` 不要）。`matplotlib` などの可視化ライブラリは必須依存に含めない。
   - 独自例外クラスは定義せず、Python 標準例外のみを使用する。
4. **JSON 連携と副作用の排除**
   - コア API は標準出力への `print` やダイアログ表示を行わない。
   - 異常（計算不能）は例外、妥当性上の注意（誤差大など）は結果オブジェクトの `warnings` で返す。
   - 主要な結果型は `to_dict()` で JSON シリアライズ可能な辞書に変換できる。

---

## 2. モジュール構成

```text
src/vrmcurves/
├── __init__.py      # パブリック API の再エクスポート
├── __main__.py      # CLI エントリポイント（本 API の薄いラッパー）
├── _optimize.py     # NumPy のみの非線形最小二乗ソルバー（LM 法）
├── bezier.py        # CubicBezier 幾何ユーティリティ
├── circ.py          # 円曲線計算
└── trans.py         # 緩和曲線計算（第1段階・第2段階・一気通貫）
```

利用者は原則としてトップレベルからインポートできる。

```python
import vrmcurves as vc
```

---

## 3. 例外方針（標準例外のみ）

| 例外 | 発生するケース |
| --- | --- |
| `ValueError` | 入力値・適用条件が不正（例: `radius <= 0`、`angle` が範囲外、`radius + offset <= 0`、無効な制御点形状） |
| `RuntimeError` | 第1段階の数値最適化が収束しない、算出されたオフセット幾何が無効（カスプ・折り返し・ハンドル逆転） |

---

## 4. 基本データ型：`CubicBezier`（`bezier.py`）

4つの制御点 $`(P_0, P_1, P_2, P_3)`$ を `shape (4, 2)`, `dtype=np.float64` の読み取り専用配列で保持するイミュータブルクラス。

### 4.1 コンストラクタ・プロパティ

```python
@dataclass(frozen=True)
class CubicBezier:
    points: NDArray[np.float64]  # shape (4, 2), writeable=False

    @classmethod
    def from_points(
        cls,
        p0: Sequence[float] | NDArray[np.float64],
        p1: Sequence[float] | NDArray[np.float64],
        p2: Sequence[float] | NDArray[np.float64],
        p3: Sequence[float] | NDArray[np.float64],
    ) -> CubicBezier: ...

    @property
    def p0(self) -> NDArray[np.float64]: ...
    @property
    def p1(self) -> NDArray[np.float64]: ...
    @property
    def p2(self) -> NDArray[np.float64]: ...
    @property
    def p3(self) -> NDArray[np.float64]: ...

    @property
    def origin(self) -> NDArray[np.float64]:
        """始点 p0（絶対座標）。"""

    @property
    def relative_points(self) -> NDArray[np.float64]:
        """p0 を原点 (0, 0) とした相対制御点 shape (4, 2)。VRMNX 入力用。"""
```

### 4.2 評価メソッド

`t` はスカラー `float` と 1次元配列 `NDArray[np.float64]` の両方を受け付ける。曲率計算では分母下限 $`\varepsilon = 10^{-12}`$ を適用する。

| メソッド | 戻り値（`t` が配列のとき） | 説明 |
| --- | --- | --- |
| `pos(t)` | `shape (N, 2)` | 曲線上の位置 $`\mathbf{P}(t)`$ [mm] |
| `first_derivative(t)` | `shape (N, 2)` | 1階微分 $`\mathbf{P}'(t)`$ |
| `second_derivative(t)` | `shape (N, 2)` | 2階微分 $`\mathbf{P}''(t)`$ |
| `speed(t)` | `shape (N,)` | 速さ $`\Vert{}\mathbf{P}'(t)\Vert{}_2`$ |
| `curvature(t)` | `shape (N,)` | 符号付き曲率 $`\kappa(t)`$ [1/mm] |
| `unit_tangent(t)` | `shape (N, 2)` | 単位接線ベクトル $`\mathbf{t}(t)`$ |
| `unit_normal(t)` | `shape (N, 2)` | 外側（進行方向左向き）単位法線 $`(t_y, -t_x)`$ |
| `arc_length(n_samples=400)` | `float` | 台形則による全長 [mm] |
| `arc_lengths(t)` | `shape (N,)` | $`t`$ 配列に対する累積弧長 $`s(t)`$ [mm] |
| `shifted_to_origin()` | `CubicBezier` | `p0` を `(0, 0)` に平行移動した曲線 |
| `to_dict()` | `dict` | `{"points": [[x, y], ...], "relative_points": [[x, y], ...]}` |

※ 将来的に左カーブ対応が必要になった場合は、`mirror_y()` や座標変換メソッド（平行移動・回転）をここに追加する。

---

## 5. 円曲線 API（`circ.py`）

### 5.1 結果型

```python
@dataclass(frozen=True)
class CircularCurveResult:
    radius: float        # 半径 [mm]
    angle: float         # 交角 [deg]
    curve: CubicBezier   # p0=(0, 0), 始端接線=(1, 0) の制御点

    @property
    def arc_length_exact(self) -> float:
        """理論円弧長 R * rad(angle) [mm]。"""

    def to_dict(self) -> dict: ...
```

### 5.2 関数

```python
def circular_curve(
    radius: float,
    angle: float,
) -> CircularCurveResult:
    """円曲線を近似する3次ベジエ曲線を計算する。

    Args:
        radius: 曲線半径 [mm]（> 0）
        angle: 交角 [deg]（0 < angle < 180）
    Raises:
        ValueError: radius <= 0 または angle が範囲外の場合
    """
```

※ 既存の `BezierCirc` クラスは削除し、`circular_curve()` に置換する（`np.matrix` も排除し `np.ndarray` で実装）。

---

## 6. 緩和曲線 API（`trans.py`）

### 6.1 オプション・評価結果型

```python
@dataclass(frozen=True)
class TransitionOptions:
    """第1段階最適化のパラメータ（spec_30trans.md 4.4節の既定値）。"""
    n_samples: int = 50
    w_end: float = 10.0
    alpha_deriv: float = 0.05
    gamma_length: float = 0.01
    n_eval: int = 400


@dataclass(frozen=True)
class TransitionEvaluation:
    """単線緩和曲線の評価指標。"""
    arc_length: float         # 全弧長 [mm]
    kappa_start: float        # 始端曲率 [1/mm]（制約上 ~0）
    kappa_end: float          # 終端曲率 [1/mm]（制約上 ~1/R）
    kappa_min: float          # 最小曲率 [1/mm]
    radius_end: float         # 終端等価半径 [mm]
    max_abs_cd: float         # 無次元カント不足量の最大絶対値 max|Cd~(t)|
    optimizer_cost: float     # 最適化コスト
    warnings: tuple[str, ...] # 注意事項メッセージ


@dataclass(frozen=True)
class ParallelEvaluation:
    """複線オフセット緩和曲線の評価指標。"""
    arc_length: float         # Q の全弧長 [mm]
    max_spacing_error: float  # 真の複線間隔誤差の最大絶対値 [mm]
    rms_spacing_error: float  # 真の複線間隔誤差の RMS [mm]
    max_abs_delta_t: float    # 同一断面でのパラメータ差 max|t - t_nearest|
    kappa_start: float        # 始端曲率 [1/mm]
    kappa_end: float          # 終端曲率 [1/mm]
    kappa_min: float          # 最小曲率 [1/mm]
    radius_end: float         # 終端等価半径 [mm]
    max_abs_cd: float         # max|(R+D)*kappa_Q(t) - t|
    min_speed: float          # min ||Q'(t)||_2
    min_offset_factor: float  # 基準曲線上の min(1 + D*kappa_P(t))
    warnings: tuple[str, ...] # 注意事項メッセージ
```

### 6.2 結果型

```python
@dataclass(frozen=True)
class TransitionResult:
    """第1段階（基準緩和曲線）の計算結果。"""
    radius: float
    angle: float              # 交角 [deg]
    curve: CubicBezier
    evaluation: TransitionEvaluation
    options: TransitionOptions

    @property
    def exit_curve(self) -> CubicBezier:
        """出口側（t=0 で曲率 1/R・カント最大、t=1 で曲率 0・カント 0）の制御点 P4..P7。"""

    def to_dict(self) -> dict: ...


@dataclass(frozen=True)
class ParallelTransitionResult:
    """第2段階（オフセット緩和曲線）の計算結果。"""
    base_radius: float
    angle: float              # 交角 [deg]
    offset: float             # D [mm]（>0 外線, <0 内線）
    target_radius: float      # R + D [mm]
    curve: CubicBezier        # 絶対座標（p0 = q0）
    evaluation: ParallelEvaluation

    @property
    def origin(self) -> NDArray[np.float64]:
        """基準点 q0（絶対座標）。"""

    @property
    def relative_points(self) -> NDArray[np.float64]:
        """q0 基準の相対制御点 shape (4, 2)。VRMNX 入力用。"""

    @property
    def exit_curve(self) -> CubicBezier:
        """出口側（t=0 で曲率 1/(R+D)・カント最大、t=1 で曲率 0・カント 0）の相対制御点 P4..P7。"""

    def to_dict(self) -> dict: ...


@dataclass(frozen=True)
class TransitionCurveSet:
    """第1段階＋第2段階を一気通貫で計算した結果セット。"""
    base: TransitionResult
    offsets: tuple[ParallelTransitionResult, ...]

    def get_offset(self, offset: float) -> ParallelTransitionResult:
        """指定したオフセット距離の結果を取得する（見つからなければ KeyError）。"""

    def to_dict(self) -> dict: ...
```

### 6.3 関数

```python
def transition_curve(
    radius: float,
    angle: float,
    *,
    options: TransitionOptions | None = None,
) -> TransitionResult:
    """第1段階：kappa(0)=0, kappa(1)=1/R を厳密に満たす基準緩和曲線を求める。

    Raises:
        ValueError: radius <= 0 または not (0 < angle < 90)
        RuntimeError: 最適化が収束しなかった場合、または算出された曲線のハンドル配置が無効な場合
    """


def offset_transition_curve(
    base: TransitionResult,
    offset: float,
    *,
    n_eval: int = 400,
    n_ref_dense: int = 4000,
) -> ParallelTransitionResult:
    """第2段階：基準緩和曲線から距離 offset [mm] だけオフセットした緩和曲線を閉形式で求める。

    Raises:
        ValueError: base.radius + offset <= 0 の場合
        RuntimeError: オフセット折り返し (1 + D*kappa_P <= 0) やハンドル逆転が生じた場合
    """


def transition_curve_set(
    radius: float,
    angle: float,
    offsets: Sequence[float] = (),
    *,
    options: TransitionOptions | None = None,
    n_ref_dense: int = 4000,
) -> TransitionCurveSet:
    """第1段階（基準曲線）と第2段階（複数オフセット）を一気通貫で計算する。"""
```

※ `offsets` に空シーケンス（既定）を渡した場合は `base` のみ計算して返す。

---

## 7. 利用例

```python
import vrmcurves as vc

# 1. 円曲線
circ = vc.circular_curve(radius=495.0, angle=30.0)
print(circ.curve.relative_points)

# 2. 単線緩和曲線（第1段階）
base = vc.transition_curve(radius=835.0, angle=15.0)
print(base.curve.points)
print(base.evaluation.max_abs_cd)

# 3. 複線緩和曲線（既存 base から1本だけオフセット）
inner = vc.offset_transition_curve(base, offset=-34.0)
print(inner.origin)           # q0 (絶対座標)
print(inner.relative_points)  # VRMNX 入力用の相対座標 (4, 2)
print(inner.evaluation.max_spacing_error)

# 4. 複線緩和曲線（一気通貫: R, theta, D リスト）
curve_set = vc.transition_curve_set(
    radius=835.0,
    angle=15.0,
    offsets=[-34.0, 34.0, 68.0],
)
for res in curve_set.offsets:
    print(f"D={res.offset:+g}, R={res.target_radius:g}, e_max={res.evaluation.max_spacing_error:.4f} mm")
    print(res.relative_points)
```

---

## 8. 将来の拡張メモ

- **複線曲線のオフセット対象**：将来、任意の `CubicBezier` を直接オフセットしたくなった場合は `offset_bezier_curve` 等を追加する。
- **左カーブ対応**：必要になった段階で `direction: Literal["right", "left"]` 引数または `CubicBezier.mirror_y()` を追加する。
- **CLI 仕様**：[src/vrmcurves/\_\_main\_\_.py](../../src/vrmcurves/__main__.py) は本 API を呼び出す薄いラッパーとして別仕様書（例：`spec_52cli.md`）で定義する。
