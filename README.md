# When Can a Stereo Matcher Commit? Worst-Case Coverage over Finite Correspondence Sets

**ICCV 投稿稿與補充材料**：[論文正文 (PDF)](paper/main.pdf) · [正文 LaTeX 原始碼](paper/main.tex) · [補充材料 (PDF)](paper/supplement.pdf) · [補充材料 LaTeX 原始碼](paper/supplement.tex) · [論文驗證測試](test_paper.py)

## 論文摘要與核心成果

1. **有限格點高斯偏移模型（Theorem 1）**：在任意正誤差預算 $\alpha>0$ 與有限搜尋半徑 $R$ 下，最差狀態覆蓋率 $V(R,\alpha)$ 恆大於零；隨 $R\to\infty$，依臨界閾值 $\alpha_*=1-1/T(1)$ 呈現常數 $\Theta(1)$（$\alpha>\alpha_*$）、多項式 $\Theta(R^{-m})$（$\alpha=\alpha_*$）與指數衰減 $\lim_{R\to\infty}-\log V/R^2 = a_*(a_*-1)/2$（$\alpha<\alpha_*$）。三狀態特例（$\sigma=0.34,\alpha=0.01$）經有理數區間證書鎖定於 $0.30837412618 < V < 0.30837412642$（見 `exact_gate.py`）。
2. **固定查詢池的同時審計與槽位門檻（Lemma 1、Theorem 2、Proposition 1）**：對任意凍結評分器，以獨立伯努利抽查結合非負超鞅（prefix martingale）同時界定所有置信門檻與狀態的剩餘次數，並透過線性規劃最佳化隨預測槽位調整的混合門檻政策。在 $\sigma=0.34, L=1$ 高斯模型中，共用門檻在 $\alpha=0.01$ 下覆蓋率為 $0\%$，而分槽門檻可達 $30.8311\%$（理論極限 $30.8374\%$）。
3. **真實雙目立體匹配與外部 SOTA 基準對照（Middlebury v3 + ETH3D，共 254,559 筆查詢）**：
   - 在 $p=0.5$ 抽查與 $\alpha=\beta=0.10$ 預算下（SG 評分器），分槽門檻將未審計餘集的平均最低槽位覆蓋率從共用門檻的 **22.01%** 提升至 **34.00%**（Middlebury，+11.99 個百分點），以及從 **49.35%** 提升至 **57.01%**（ETH3D，+7.65 個百分點），且在全部 20 次切分中達成 **0/20** 違規；加入平均覆蓋率下界約束（Matched）後仍保留 **+7.31** 與 **+5.98** 個百分點增益（平均僅差 $-0.014$ 與 $-0.103$ 個百分點）。
   - **與四種外部 SOTA 校準與拒答基線同場比較（[external_baselines.py](bench/external_baselines.py)）**：涵蓋 Learn-then-Test（`LTT-FST` / `LTT-Holm`）、精確 Clopper–Pearson + 3D Holm 多重檢定（`CP-Holm-3D`）、無放回 Beta-Binomial 信賴序列（`WSR-PPR`）與非條件類別誤差拒答（`Kalan-CC`）。在 SG 評分器全數五種抽查比例（$p \in \{0.10, 0.15, 0.20, 0.35, 0.50\}$）與全部三種特徵骨幹（Base / HIT / SG）中，`Slot-wise` 的實測最低覆蓋率 $C$ 均居首位；在 $p=0.10$ 下認證覆蓋率 $v^-$ 領先最佳外部基線 **+3.56**（Middlebury）與 **+2.40 / +10.00** 個百分點（ETH3D），並將認證目標最低覆蓋率（Middlebury $25\%$、ETH3D $49.5\%$）所需標註量縮減 **$1.75\times$–$2.33\times$**（Middlebury `15.7k` vs. `36.6k`；ETH3D `30.0k` vs. `52.5k`）。同時揭露 `Kalan-CC` 在 $p=0.10$ Middlebury 雖滿足非條件誤差卻產生 `17/20` 次選擇性風險違規（$E=82.10\%$），以及單張影像異質性與跨場景遷移失敗案例。

## 論文與實驗重現指令

請使用既有的 `.paper-env` 虛擬環境與 TinyTeX（單執行緒 CPU）：

~~~powershell
.\.paper-env\Scripts\python.exe -m unittest -v
.\.paper-env\Scripts\python.exe exact_gate.py
.\.paper-env\Scripts\python.exe bench\bridge.py
.\.paper-env\Scripts\python.exe bench\frontier.py
.\.paper-env\Scripts\python.exe bench\external_baselines.py
.\.paper-env\Scripts\python.exe bench\diagnostics.py
.\.paper-env\Scripts\python.exe bench\figures.py

$env:TEXINPUTS = (Resolve-Path tmp\tex).Path + ";"
Push-Location paper
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape main.tex
bibtex main
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape main.tex
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape main.tex
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape supplement.tex
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape supplement.tex
pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape supplement.tex
Pop-Location
~~~

---

# 方向 A ｜ 同向錯誤回環與弱可觀測性

**第四階段**　[有限候選反例、三種衰減速度與文獻核對](FINITE_AUDIT.md) · [英文證明草案](FINITE_THEOREM.md)

**第三階段**　[決策率上界、臨界漸近式與圖](FRONTIER.md) · [完整格點快速求解與校準對照](POSTERIOR.md)

**第二階段**　[未知分群的條件風險與可決策分界](THEORY.md) · [百萬次失配測試與文獻定位](EVIDENCE.md)

**第一階段結論**　保留方向 A，先研究「何時能分辨兩個位移假設」。在合成倉庫的配對測試裡，縱向雜訊放大會拉大 GNC-GM 的成功率差距。原先關於「30% 結構化離群值就會讓多種後端普遍失效」的猜想沒有得到支持。

## 快速重跑

在本目錄開啟 PowerShell。只需 Python 和 NumPy，實測環境為 Python 3.14、NumPy 2.5.5，單執行緒 CPU。

~~~powershell
python theory_check.py
python -m unittest -v
python paired_check.py
python paired_check.py --holdout
python run_kill_test.py --trials 12
~~~

只跑第一行即可檢查公式、模擬誤判率與倉庫的線性化分離度。腳本會覆寫 results 下對應的輸出檔。

## 主實驗

固定 51 個節點、16 條真回環與 11 條假回環，實際離群比例 40.74%。兩組使用相同軌跡、端點、感測雜訊與 4 m 的位移幅度。同向組全部沿世界座標 +x 偏移，混合組隨機選 5 條改成 −x。兩組共用按 +x 假設選出的端點，故混合組只控制位移方向，沒有模擬獨立的地點辨識流程。所有回環最小索引間距為 12。成功條件為 SE(2) 對齊後平移 ATE RMSE ≤ 0.50 m。

下表是本地 GNC-GM 實作對 100 組新種子的結果。每組使用 10000 + 37t，t 從 0 到 99。縱向里程計標準差為 0.03a m，橫向固定為 0.03 m，求解器採相應資訊矩陣。改變 a 也會改變量測雜訊。

| a | 位移 | 成功次數 | 平均 ATE | 真回環召回率 | 假回環接受率 |
|---|---|---:|---:|---:|---:|
| 1 | 同向 | 100/100 | 0.121 m | 51.6% | 0.0% |
| 1 | 混合 | 100/100 | 0.078 m | 80.6% | 0.0% |
| 5 | 同向 | 63/100 | 0.480 m | 45.3% | 5.5% |
| 5 | 混合 | 99/100 | 0.196 m | 78.4% | 0.1% |

a = 5 時，63 組皆成功，36 組只有混合成功，1 組皆失敗。同向組的 37 次失敗中，有 22 次只誤收一條假回環。不能推論整群假回環都被接受。新種子只改變雜訊、回環選取與正負分配，倉庫幾何固定。

**影響結果的實驗修正**　用生成器的回訪起點 36 取代中點 25，讓生成的縱向雜訊和資訊矩陣一致，並延長 GNC 降溫步數上限。初版未限制假回環間距，12 組探索種子在 a = 5 時同向成功 1 次、混合 8 次，11 次同向失敗有 10 次接受了邊 (32, 37)。統一間距後，同向成功 8 次、混合 12 次。兩版分別留在 [未限制間距](results/paired_no_gap.json) 與 [統一間距](results/paired.json)。[100 組複驗](results/holdout.json) 採統一間距。

## 可識別性的最小模型

考慮白化後線性模型

$$
y = Ax + h b + \epsilon,\quad h\in\{0,1\},\quad \epsilon\sim N(0,I).
$$

其中 x 是未知軌跡增量，b 是兩個指定回環假設的量測差。設 P 為投影到 A 的列向量所張成空間之外的正交投影，即 $P=I-AA^\dagger$。定義

$$
D = \min_v \|b-Av\|_2 = \|Pb\|_2.
$$

**判據與推導**　兩個假設的可能均值集合為 $\mathrm{col}(A)$ 與 $b+\mathrm{col}(A)$。兩者重合恰好等價於 $D=0$。若把 A 分成可信邊與候選邊兩塊，且可信邊位移為零，則完全混淆要求存在同一個 v 使 $A_{\rm trusted} v=0$ 且 $A_{\rm candidate}v=b_{\rm candidate}$。僅有小特徵值不足以推出這個結論。

分別對兩個假設消去 x，最小殘差平方為 $\|Py-hPb\|^2$。等先驗下比較兩殘差，當 $(Pb)^T Py>D^2/2$ 就選 1。此統計量在兩個假設下的均值分別為 0 和 $D^2$，變異數同為 $D^2$，故此判決的錯誤率為 $\Phi(-D/2)$。D 為零時隨機猜測，錯誤率為 50%。

**兩趟行程的一維特例**　兩趟間有一條標準差為 $\tau$ 的里程計約束。m 條回環各有獨立標準差 $\sigma$，共同偏移量是 0 或 $\Delta$。回環平均值減去里程計量測會消去未知平移，故

$$
D=\frac{|\Delta|}{\sqrt{\tau^2+\sigma^2/m}},\qquad
\lim_{m\to\infty} P_e=\Phi\left(-\frac{|\Delta|}{2\tau}\right).
$$

增加同一群回環只能降低獨立雜訊。當 $\Delta=4$ m、$\tau=4$ m、$\sigma=0.04$ m，1 條和 16 條的理論誤判率都約 30.85%。16 條時，20,000 次模擬得到 30.64%。此處 $\tau$ 指整段相對平移的不確定度，與上表單步雜訊不同。見 [理論檢查輸出](results/theory.json)。

**適用範圍**　倉庫檢查使用真值幾何與預先指定的候選群，僅用於分析。在種子 1000、a = 5、只信任里程計時，同向 D = 5.36，混合 D = 86.22。再把 16 條真回環設為可信，同向 D 升到 65.62。這些值取自線性化且已指定候選邊的模型，不能當成未知資料關聯下非線性 GNC 的誤判率。下一個可驗證問題是未知候選群時，能否從觀測量構造可信的延後決策條件。

## 五種求解器的探索性比較

[成功率曲線](results/kill_test_curve.svg) · [數值與設定](results/kill_test_results.json)

每個點使用相同 12 組探索種子。隨機組同時改變端點與相對姿態，因果解讀應以配對實驗為主。圖上為目標比例，實際比例見 JSON 的 realized_pct。0% 時沒有假回環，程式以 0 填入假回環接受率。

目標 30% 同向組的 GNC-GM 成功 11/12，50% 時為 0/12。PCM 採貪婪團搜尋。IPC-proxy 是自製近似，未執行官方 TACO。MH-proxy 為多假設啟發式評分，未實作可識別性證書或延後決策。40% 同向組的 PCM 與 MH-proxy 都成功 12/12，但真回環召回率分別僅 26.0% 與 18.8%。現有結果不足以主張新方法優於 PCM。
