# Film Grain Lab

物理ベースのフィルムグレイン / フィルムエミュレーション・シミュレータ(WebGPU、純静的 — GitHub Pages でホスト可能)。

ブラウザ: WebGPU 対応の Chrome / Edge。YouTube の取り込みは Element Capture 対応の Chrome 132+ 推奨。

## 何を再現しているか

実フィルムの光学・化学の流れをシェーダー内で順に再現する:

1. **露光** — 入力 (bt709) をシーンリニア (ACES AP1) に変換し、露出 (EV)・フリッカーを適用
2. **ハレーション** — 乳剤を透過しベースで反射した光が、主に赤感光層 (最下層) を再露光
3. **3層乳剤の分光感度** — R感光→シアン / G感光→マゼンタ / B感光→イエローの 3 層。層間クロストーク行列で色反応を模す
4. **特性曲線 (H&D)** — 層ごとのロジスティック曲線で現像率を決定 (Dmin / Dmax / γ は層ごと。オレンジマスクは層別 Dmin 差で発生)
5. **グレイン** — 現像された銀粒子 / 色素雲を **Boolean モデル** (Newson, Delon, Galerne — IPOL 2017) で生成:
   - **物理モード**: 粒子中心を非一様 Poisson 過程 (λ = −ln(1−p)/πE[r²])、半径を対数正規でサンプルし、ガウスフィルタ透過率をモンテカルロ推定。解像度非依存 — 拡大すると個々の粒子が解像される
   - **高速近似モード**: フィルタ後 Boolean モデルの解析分散 (cf. Zhang et al., SIGGRAPH 2023) σ² ≈ p(1−p)·a_g/(a_g+a_f) を帯域制限ガウスノイズで再現
   - 粒径は µm 単位で定義し、フィルムゲージ (35mm/16mm/8mm) と入力解像度からピクセル換算
6. **DIR カプラー** — 強く現像した層が他層を抑制 (現像抑制剤) → 彩度・色分離の向上
7. **ネガ濃度 → プリント** — プリンターライト (RGB、オレンジマスクは自動ニュートラライズ) を通してポジフィルム (2383/2393) の特性曲線で焼き付け、投影光を計算。「ネガスキャン」は対数反転のみ
8. **メカ/劣化** — ゲートウィーブ (OU 過程)、フリッカー、ビネット、ダスト、スクラッチ
9. **出力** — **ACES 2.0 トーンスケール (Daniele Evo)**。SDR (100nit) / HDR extended range (600–4000nit、`toneMapping: extended` の rgba16float キャンバス)

## ソース

- **動画 / 画像ファイル**: 開く or ドラッグ&ドロップ (ブラウザ内で完結、どこにも送らない)
- **YouTube**: URL を読み込み → 「処理を開始 (タブ共有)」。タブ共有 + Element Capture (`RestrictionTarget.fromElement`) でプレイヤーのピクセルだけを取得し、処理結果をプレイヤーの上に重ねる (yt-grade-studio と同方式)。再生操作は専用ボタン (YT IFrame API)

## 拡大

ホイールで最大 ×40 ズーム、ドラッグでパン、ダブルクリックで等倍。グレインはソース座標系の連続モデルなので、拡大しても粒子構造が正しく解像される。

## 開発

ビルド不要。任意の静的サーバーで配信:

```
python -m http.server 8777
```

`js/shaders.js` (WGSL)、`js/film.js` (フィルムストック定義)、`js/main.js` (アプリ)。

## 主な参考文献

- A. Newson, J. Delon, B. Galerne, et al. — *Realistic Film Grain Rendering* (IPOL, 2017) / *A Stochastic Film Grain Model for Resolution-Independent Rendering* (CGF, 2017)
- Zhang, Wang, Tian, Pappas — *Film Grain Rendering and Parameter Estimation* (SIGGRAPH 2023): Boolean モデルの解析統計によるリアルタイム化
- A. Norkin, N. Birkbeck — *Film Grain Synthesis for AV1 Video Codec* (DCC 2018): 自己回帰モデルによるコーデック内グレイン合成
- ACES 2.0 Output Transform (Daniele Evo tonescale)

ACES 2.0 は完全実装ではなく、トーンスケール + レシオ保存 + 簡易彩度圧縮による近似。
