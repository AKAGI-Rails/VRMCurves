# 円曲線の仕様

## 1. 目的と適用範囲

本仕様は、鉄道模型シミュレーター（VRM）のフレキシブルレール（3次ベジエ曲線）を用いて円曲線を近似構成する方法を定義する。

* **ユーザー入力**：曲線半径 $`R`$ (`mm`)、交角 $`\theta`$ (`deg`)
* **出力**：4つの制御点座標 $`\mathbf{P}_0, \mathbf{P}_1, \mathbf{P}_2, \mathbf{P}_3`$（および理論円弧長 $`R\,\theta_{\text{rad}}`$）

---

## 2. 座標系と円弧の幾何配置

[spec_00general.md](spec_00general.md) のスクリーン左手系（`+x` 右、`+y` 下、時計回り $`\theta > 0`$）のもとで、円弧を次の通り配置する。

* **始点**：$`\mathbf{P}_0 = (0,\; 0)`$
* **始端接線方向**：$`(1,\; 0)`$
* **円の中心**：$`\mathbf{C} = (0,\; R)`$
* **終点**：$`\mathbf{P}_3 = \bigl(R\sin\theta,\; R(1 - \cos\theta)\bigr)`$
* **終端接線方向**：$`(\cos\theta,\; \sin\theta)`$

ここで $`\theta`$ は内部計算でラジアン（$`\theta_{\text{rad}} = \pi\theta_{\text{deg}}/180`$）に変換する。

---

## 3. 3次ベジエ近似とハンドル長公式

始終端の接線方向を理論円弧に一致させるため、$`\mathbf{P}_1, \mathbf{P}_2`$ を接線上に配置する。

$$\mathbf{P}_1 = \mathbf{P}_0 + L(\theta)\,(1,\; 0), \qquad \mathbf{P}_2 = \mathbf{P}_3 - L(\theta)\,(\cos\theta,\; \sin\theta)$$

中点 $`t = 0.5`$ が理論円弧上 $`\bigl(R\sin(\theta/2),\; R(1 - \cos(\theta/2))\bigr)`$ に厳密一致する条件から、ハンドル長 $`L(\theta)`$ は次式で与えられる。

$$L(\theta) = \frac{4}{3}\, R \tan\!\left(\frac{\theta}{4}\right)$$

* $`\theta = 90^\circ`$ のとき $`\tan(\pi/8) = \sqrt{2} - 1`$ となり、古典的な 90° 円弧近似定数 $`\frac{4}{3}(\sqrt{2}-1)R`$ に一致する。
* 小角度（$`15^\circ \sim 45^\circ`$）に対しても、$`90^\circ`$ 定数の線形比例ではなく $`\tan(\theta/4)`$ を用いることで極めて高い円弧精度が得られる。

---

## 4. 適用条件とバリデーション

* $`R > 0`$（有限値）
* $`0^\circ < \theta < 180^\circ`$（有限値）

範囲外の入力に対しては `ValueError` を送出する（[spec_51pythonapi.md](spec_51pythonapi.md)）。

---

## 5. 精度目安と実行例

[eval_circle.py](../../scripts/tech_test/eval_circle.py) による $`R = 495\text{ mm}`$ での近似精度を示す。

| 交角 `angle` [deg] | 最大半径誤差 [mm] | 理論弧長との差 [mm] |
| ---: | ---: | ---: |
| 15 | 0.000003 | +0.000002 |
| 30 | 0.000184 | +0.000059 |
| 45 | 0.002101 | +0.000883 |
| 90 | 0.134896 | +0.109407 |
