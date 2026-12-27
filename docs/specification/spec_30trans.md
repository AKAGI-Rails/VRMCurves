# 緩和曲線の仕様

## 1. 目的と適用範囲

本仕様は、鉄道模型シミュレーター（VRM）のフレキシブルレール（3次ベジエ曲線）を用いて緩和曲線を構成するものである。
曲率とカントが緩和曲線の全長にわたってほぼ均衡になるように最適化した制御点座標
$`\mathbf{P}_0 \sim \mathbf{P}_3`$ を決定する方法を定義する。

* **ユーザー入力**：円曲線半径 $`R`$ (mm)、交角 $`\theta`$（deg）
* **出力**：4つの制御点座標 $`\mathbf{P}_0, \mathbf{P}_1, \mathbf{P}_2, \mathbf{P}_3`$
（および評価用の弧長 $`s(t)`$・曲率 $`\kappa(t)`$・無次元カント不足量 $`\widetilde{Cd}(t)`$）

---

## 2. 3次ベジエ曲線の定義

### 2.1 パラメータ表示と基底

媒介変数 $`t \in [0, 1]`$ と4つの制御点 $`\mathbf{P}_0, \mathbf{P}_1, \mathbf{P}_2, \mathbf{P}_3 \in \mathbb{R}^2`$ に対し、Bernstein基底を用いた3次ベジエ曲線は次のように定義される。

$$\mathbf{P}(t) = (1-t)^3 \mathbf{P}_0 + 3(1-t)^2 t \mathbf{P}_1 + 3(1-t) t^2 \mathbf{P}_2 + t^3 \mathbf{P}_3$$

### 2.2 導関数・速度・曲率

1階微分 $`\mathbf{P}'(t)`$、2階微分 $`\mathbf{P}''(t)`$、速度 $`v(t)`$、符号付き曲率 $`\kappa(t)`$ は次式で与える。

$$\mathbf{P}'(t) = 3(1-t)^2(\mathbf{P}_1 - \mathbf{P}_0) + 6(1-t)t(\mathbf{P}_2 - \mathbf{P}_1) + 3t^2(\mathbf{P}_3 - \mathbf{P}_2)$$

$$\mathbf{P}''(t) = 6(1-t)(\mathbf{P}_2 - 2\mathbf{P}_1 + \mathbf{P}_0) + 6t(\mathbf{P}_3 - 2\mathbf{P}_2 + \mathbf{P}_1)$$

$$v(t) = \Vert{}\mathbf{P}'(t)\Vert{}_2 = \sqrt{x'(t)^2 + y'(t)^2}$$

$$\kappa(t) = \frac{x'(t)y''(t) - y'(t)x''(t)}{\max\left(v(t)^3,\; \varepsilon\right)}$$

※ 実装（`cubic_bezier_kappa` / `cubic_bezier_derivatives`）では数値安定化のため分母下限 $`\varepsilon = 10^{-12}`$ を設ける。

### 2.3 累積弧長

原点（$`t=0`$）からの曲線長 $`s(t)`$ は台形則で数値積分する。

$$s(0) = 0, \qquad s(t_k) = \sum_{j=0}^{k-1} \frac{v(t_j) + v(t_{j+1})}{2}\,(t_{j+1} - t_j)$$

---

## 3. VRMフレキシブルレールのカント仕様

### 3.1 カントの $`t`$ に対する線形性

VRMのフレキシブルレールでは、レール内のカント角はベジエパラメータ $`t \in [0, 1]`$ に対して線形補間される。

$$C(t) = (1-t)C_0 + t C_1$$

本仕様では始端カント $`C_0 = 0`$、終端カント $`C_1 = C_{\text{end}}`$（運用上 0〜4° 固定帯を想定）を基準とし、正規化カント指標を $`t`$ そのものとして扱う。

### 3.2 カント均衡速度の仮定と無次元化

終端（$`t=1`$）において曲率 $`1/R`$ とカント $`C_{\text{end}}`$ が均衡する速度を仮定すると、均衡カント係数 $`G V^2 / g = R C_{\text{end}}`$ が成り立つ。したがって、カント不足量 $`Cd(t)`$ を $`C_{\text{end}}`$ で正規化した**無次元カント不足量**は次式となる。

$$\widetilde{Cd}(t) = \frac{Cd(t)}{C_{\text{end}}} = R\,\kappa(t) - t$$

この無次元化により、ゲージ $`G`$、重力加速度 $`g`$、カント終端角 $`C_{\text{end}}`$、均衡速度 $`V`$ は形状決定の陽な入力から外れる。

---

## 4. 曲線形状の決定の考え方と方法

### 4.1 設計思想

サイン半波長逓減曲線や3次放物線への厳密一致は、VRMの「$`t`$ 線形カント」と両立しにくい。そこで本仕様では、**$`t`$ 線形カントを前提としたときの無次元カント不足量 $`\widetilde{Cd}(t)`$ とその端点変化率を直接抑える**アプローチを採用する。

### 4.2 境界拘束と変数削減（2変数化）

始端接線方向を $`0\text{ rad}`$、終端接線方向を $`\theta\text{ rad}`$ とし、ハンドル長 $`L_1, L_2`$ を決定変数 $`\mathbf{z} = (L_1, L_2)`$ とする。

* $`\mathbf{P}_0 = (0, 0)`$
* $`\mathbf{P}_1 = (L_1, 0)`$
* $`\mathbf{P}_3 = (X, Y)`$
* $`\mathbf{P}_2 = \mathbf{P}_3 - L_2 (\cos\theta,\; \sin\theta)`$

始端での負曲率（逆反り）を完全に防ぐための始端曲率ゼロ制約 $`\kappa(0) = 0`$ と、終端曲率制約 $`\kappa(1) = 1/R`$ をともにハード制約として課すことで、終端座標 $`(X, Y)`$ は次式で一意に決定する（結果として $`P_{2y} = 0`$）。

$$Y = L_2 \sin\theta, \qquad X = L_1 + L_2 \cos\theta + \frac{3 L_2^2}{2 R \sin\theta}$$

※ $`\kappa(1) \ge 1/R`$ を許容する場合でも、最適化結果はほぼ $`\kappa(1) = 1/R`$ に張り付くため、本仕様では等式制約 $`\kappa(1) = 1/R`$ を採用する。

### 4.3 最適化定式化（非線形最小二乗）

離散格子 $`t_k = k/N`$（$`k = 0, \dots, N`$、$`\Delta t = 1/N`$）上で、次の残差ベクトル $`\mathbf{r}(\mathbf{z})`$ のノルム二乗 $`\frac{1}{2}\Vert{}\mathbf{r}(\mathbf{z})\Vert{}_2^2`$ を最小化する。

1. **無次元カント不足量残差**（始端重み $`w_{\text{end}}`$、その他 $`1`$）：

$$r_{\text{cd},k} = \sqrt{w_k}\,\bigl(R\,\kappa(t_k) - t_k\bigr)$$


2. **端点変化率のソフト制約**（$`\widetilde{Cd}'(0), \widetilde{Cd}'(1) \approx 0`$）：

$$r_{\text{deriv},0} = \sqrt{\alpha_{\text{deriv}}}\,\frac{\widetilde{Cd}(t_1) - \widetilde{Cd}(t_0)}{\Delta t}, \qquad r_{\text{deriv},1} = \sqrt{\alpha_{\text{deriv}}}\,\frac{\widetilde{Cd}(t_N) - \widetilde{Cd}(t_{N-1})}{\Delta t}$$


3. **弦長スケール正則化**（基準スケール $`s_{\text{ref}} = \max(R\theta, 1)`$ からの極端な逸脱防止）：

$$r_{\text{len}} = \sqrt{\gamma_{\text{length}}}\,\frac{\Vert{}\mathbf{P}_3 - \mathbf{P}_0\Vert{}_2 - s_{\text{ref}}}{s_{\text{ref}}}$$



ソルバーは NumPy のみによる境界制約付き Levenberg-Marquardt 法（`vrmcurves._optimize.least_squares_lm`）を使用する。

### 4.4 プロトタイプ既定パラメータと制約

* 探索範囲：各変数 $`\mathbf{z}_i \in [0.01\,s_{\text{ref}},\; 3.0\,s_{\text{ref}}]`$
* 初期値：$`(s_{\text{ref}}/3,\; s_{\text{ref}}/3)`$
* 既定重み：$`N = 50`$、$`w_{\text{end}} = 10.0`$、$`\alpha_{\text{deriv}} = 0.05`$、$`\gamma_{\text{length}} = 0.01`$
* 適用前提：$`R > 0`$、$`0^\circ < \theta < 90^\circ`$（$`\sin\theta \neq 0`$）
* 座標系：[spec_00general.md](spec_00general.md) のスクリーン左手系（`+x` 右、`+y` 下、時計回り $`\theta > 0`$）


## 5. 実行例

第1段階（$`\kappa(0)=0,\; \kappa(1)=1/R`$ ハード制約版、[eval_transition_parallel.py](../../scripts/tech_test/eval_transition_parallel.py)）での実行結果を示す。

```text title="結果 (R=495 mm, theta=15 deg)"
success=True, cost=5.057754e-03, k(0)=+0.00000/m, k_min=+0.00000/m, R_end=495.000 mm, max|Cd~|=0.00350
P0: (  0.0000,   0.0000) mm
P1: ( 83.7390,   0.0000) mm
P2: (171.9186,   0.0000) mm
P3: (255.7453,  22.4613) mm
```

```text title="結果 (R=835 mm, theta=15 deg)"
success=True, cost=5.057754e-03, k(0)=+0.00000/m, k_min=+0.00000/m, R_end=835.000 mm, max|Cd~|=0.00350
P0: (  0.0000,   0.0000) mm
P1: (141.2567,   0.0000) mm
P2: (290.0040,   0.0000) mm
P3: (431.4088,  37.8893) mm
```

重みパラメータや、実装の差に起因する初期値の違いによって結果は変わる可能性がある。

---

## 6. 出口側緩和曲線（カント・曲率の逓減側）

VRM のフレキシブルレールでは出口側の緩和曲線が別部品となり、$`t=0`$ で曲率 $`1/R`$・最大カント（例：4°）、$`t=1`$ で曲率 $`0`$・カント $`0^\circ`$ となる。

入口側制御点 $`\mathbf{P}_0 = (x_0, y_0), \dots, \mathbf{P}_3 = (x_3, y_3)`$ に対し、左右反転（$`x`$ 軸方向鏡映）・パラメータ反転・始点 $`\mathbf{P}_4 = (0, 0)`$ への平行移動を行うと、同じ右カーブ（曲率符号 $`\kappa \ge 0`$）を保ったまま出口側制御点 $`\mathbf{P}_4 \sim \mathbf{P}_7`$ が得られる。

$$\begin{aligned}
\mathbf{P}_4 &= (0,\; 0) \\
\mathbf{P}_5 &= (x_3 - x_2,\; y_2 - y_3) \\
\mathbf{P}_6 &= (x_3 - x_1,\; y_1 - y_3) \\
\mathbf{P}_7 &= (x_3 - x_0,\; y_0 - y_3)
\end{aligned}$$

入口側が $`\mathbf{P}_0=(0,0),\; y_1=y_2=0`$ を満たす場合、$`y_5 = y_6 = y_7 = -y_3`$ となる。この変換により全区間で $`\kappa_{\text{exit}}(t) = \kappa_{\text{entry}}(1 - t)`$ が厳密に成立する（始端接線角 $`-\theta`$、終端接線角 $`0^\circ`$）。

```text title="結果例 (R=495 mm, theta=15 deg 出口側)"
P4: (  0.0000,   0.0000) mm
P5: ( 83.8268, -22.4613) mm
P6: (172.0064, -22.4613) mm
P7: (255.7453, -22.4613) mm
```
