# human-link-ai

Node2Vec を使って人物間の関係をグラフとして表現し、相性の良いチーム候補を推薦する Python プロトタイプです。  
人物データのスキル、価値観、志向性から疑似グラフを構築し、埋め込みとクラスタリングを使って補完性の高いチームを見つけます。

## 構成

```text
.
├── README.md
├── requirements.txt
├── app.py
├── data/
│   └── sample_users.csv
└── src/
    ├── preprocess.py
    ├── graph_builder.py
    ├── embedding.py
    ├── clustering.py
    ├── recommender.py
    └── visualize.py
```

## セットアップ方法

### Anaconda / Miniconda を使う場合

```bash
conda env create -f environment.yml
conda activate human-link-ai
```

依存追加後に更新したい場合は、以下も使えます。

```bash
conda env update -f environment.yml --prune
```

### venv を使う場合

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 起動方法

```bash
streamlit run app.py
```

起動後、ブラウザで表示される画面から以下を確認できます。

- ユーザー一覧
- 推薦チーム
- グラフ可視化
- クラスタ別表示
- 再計算

## Node2Vec とは

Node2Vec は、グラフ上のノードをベクトルに変換する手法です。  
ランダムウォークでノードの近傍関係をたどり、その共起関係をもとに各ノードの埋め込みを学習します。

このプロトタイプでは、各人物をノード、人物間の相性スコアを重み付きエッジとして扱います。  
そのうえで Node2Vec により「似ている人」「近い文脈にいる人」「補完関係がある人」を低次元ベクトルに圧縮し、推薦やクラスタリングに利用します。

## 実装の流れ

1. `sample_users.csv` を読み込む
2. 数値特徴量を標準化する
3. 類似度と補完性スコアを計算する
4. 上位 `k` 件の関係でグラフを構築する
5. Node2Vec で埋め込みを学習する
6. KMeans でクラスタリングする
7. 3〜5 人のチーム候補を複数生成する
8. PCA または t-SNE で 2 次元可視化する

## チーム推薦ロジック

単純に似ている人だけを集めず、以下を加味しています。

- `skill_engineering` が高い人には `skill_business` が高い人を組み合わせる
- 各チームに `leadership` が高い人を 1 人以上入れる
- `mission_social` と `mission_profit` の偏りが小さくなるようにする
- 埋め込み空間で近い人と、クラスタの多様性も一部加味する

## 実行手順

1. `conda env create -f environment.yml`
2. `conda activate human-link-ai`
3. `streamlit run app.py`
4. サイドバーでパラメータを調整し、`再計算` ボタンで結果を更新

## 今後 GNN へ拡張する方向性

今後は Node2Vec ベースの特徴表現から、GNN へ段階的に拡張できます。

- GraphSAGE や GAT でノード特徴と近傍構造を同時学習する
- 実チームの成功データを教師信号としてリンク予測やチームスコア学習を行う
- 時系列での関係変化を取り込み、継続的にチーム編成を最適化する

## 改善案

1. 実データ対応  
人事評価、プロジェクト実績、過去の協業履歴を取り込み、疑似スコアではなく実績ベースのグラフを作る。

2. 推薦根拠の説明強化  
各チーム候補に対して「なぜ推薦されたか」をスコア分解して表示し、納得感を高める。

3. 学習手法の高度化  
Node2Vec に加えて GNN、制約付き最適化、学習 to rank を導入し、推薦品質と運用性を改善する。

4. 整数最適化によるチーム編成  
各チーム 1 リーダー、人数上限、スキル補完、ミッションバランスなどを制約条件として定式化し、OR-Tools や PuLP で最適な割当を探索する。
