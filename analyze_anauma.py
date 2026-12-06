import os
import glob
import numpy as np
import pandas as pd

CSV_PATH = "ml_target_data.csv"
REPORT_PATH = "anauma_report.txt"

# メモリ節約＆高速化のため、穴馬解明に直結するコア特徴量を厳選して読み込む
TARGET_COLS = [
    "race_id", "date", "distance", "condition", "race_name",
    "枠番", "馬番", "馬名", "性齢", "斤量", "脚質", "調教評価", "rank_num",
    "is_right_turn", "is_steep_hill", "kinryo_weight_ratio", "kinryo_weight_ratio_race_zscore", "kinryo_weight_ratio_race_rank",
    "prev1_rank_num", "prev2_rank_num", "prev3_rank_num",
    "prev1_rank_num_race_rank",
    "prev1_タイム指数", "prev1_タイム指数_race_zscore", "prev1_タイム指数_race_rank",
    "ema3_タイム指数_race_zscore", "ema5_タイム指数_race_zscore",
    "max_タイム指数", "ratio_to_max_タイム指数", "trend_3_10_タイム指数",
    "調子偏差値_race_zscore", "調子偏差値_race_rank",
    "prev1_調子偏差値_race_zscore", "trend_3_10_調子偏差値",
    "同条件_馬場指数_race_zscore", "同距離_馬場指数_race_zscore", "他距離_馬場指数_race_zscore",
    "prev1_上り_race_zscore", "prev1_上り_race_rank", "ema3_上り_race_zscore",
    "prev1_通過_race_rank", "ema3_通過_race_rank",
    "prev1_weight_change",
    "interval_days", "is_long_rest", "is_dev_up_after_rest",
    "horse_win_rate", "horse_place_rate", "horse_place_rate_race_rank",
    "jockey_win_rate", "jockey_place_rate_race_zscore", "jockey_surface_place_rate_race_zscore",
    "trainer_place_rate_race_zscore", "jockey_trainer_combo_place_rate_race_zscore",
    "train_eval_num", "train_eval_num_race_zscore", "train_eval_num_race_rank",
    "comment_pos", "comment_neg", "comment_score", "comment_score_race_zscore",
    "race_nige_count", "pace_high_advantage", "race_expected_pace",
]


def try_merge_odds(df):
    """同フォルダ内にオッズ・人気を含む元CSVがあれば自動検知してマージする"""
    candidates = [
        f for f in glob.glob("*.csv")
        if os.path.basename(f) not in ["ml_target_data.csv", "future_races.csv"]
    ]
    for path in candidates:
        try:
             header = pd.read_csv(path, nrows=1, encoding="utf-8-sig").columns.tolist()
        except Exception:
            try:
                header = pd.read_csv(path, nrows=1, encoding="cp932").columns.tolist()
            except Exception:
                continue

        odds_col = next((c for c in header if c in ["オッズ", "単勝", "単勝オッズ", "odds"]), None)
        pop_col = next((c for c in header if c in ["人気", "単勝人気", "popularity"]), None)
        if "race_id" in header and "馬番" in header and (odds_col or pop_col):
            print(f"💡 オッズ情報を含むCSVを発見しました: {path} ({odds_col}, {pop_col}) -> 結合します")
            use_c = ["race_id", "馬番"] + [c for c in [odds_col, pop_col] if c]
            try:
                sub = pd.read_csv(path, usecols=use_c, dtype={"race_id": str, "馬番": str}, encoding="utf-8-sig")
            except Exception:
                sub = pd.read_csv(path, usecols=use_c, dtype={"race_id": str, "馬番": str}, encoding="cp932")
            sub["race_id"] = sub["race_id"].astype(str).str.zfill(12)
            sub["馬番_int"] = pd.to_numeric(sub["馬番"], errors="coerce")
            sub = sub.dropna(subset=["馬番_int"]).drop_duplicates(subset=["race_id", "馬番_int"])
            if odds_col:
                sub["単勝オッズ"] = pd.to_numeric(sub[odds_col], errors="coerce")
            if pop_col:
                sub["単勝人気"] = pd.to_numeric(sub[pop_col], errors="coerce")
            keep = ["race_id", "馬番_int"] + [c for c in ["単勝オッズ", "単勝人気"] if c in sub.columns]
            df = df.merge(sub[keep], on=["race_id", "馬番_int"], how="left")
            return df, True
    return df, False


def classify_category(df):
    r_name = df["race_name"].fillna("").astype(str)
    seirei = df["性齢"].fillna("").astype(str)
    age = pd.to_numeric(seirei.str.extract(r"(\d+)")[0], errors="coerce").fillna(0)

    is_shinba = r_name.str.contains("新馬|障害")
    is_graded = r_name.str.contains("G1|G2|G3|GI|GII|GIII|ステークス|記念|杯|賞") & (
        r_name.str.contains("G1|G2|G3|GI|GII|GIII|記念|杯")
    )
    cat = np.where(
        is_shinba, "除外",
        np.where(
            r_name.str.contains("2歳") | (age == 2), "1_2歳戦",
            np.where(
                (r_name.str.contains("3歳") & ~r_name.str.contains("3歳以上|3歳上")) | ((age == 3) & ~is_graded),
                "2_3歳戦",
                "3_古馬・重賞戦"
            )
        )
    )
    cat = np.where((cat != "除外") & is_graded, "4_重賞・格上特別", cat)
    return cat


def evaluate_rules(sub_df, base_place_rate, has_odds):
    """仮説ルールごとの好走率（3着内率）・連対率・リフト値を計算"""
    rules = []

    def add_rule(name, mask):
        cnt = int(mask.sum())
        if cnt < 100:
            return
        target = sub_df.loc[mask]
        win_r = (target["rank_num"] == 1).mean() * 100
        top2_r = (target["rank_num"] <= 2).mean() * 100
        top3_r = (target["rank_num"] <= 3).mean() * 100
        lift = top3_r / base_place_rate if base_place_rate > 0 else 0
        roi_str = ""
        if has_odds and "単勝オッズ" in target.columns:
            wins = target[target["rank_num"] == 1]["単勝オッズ"].fillna(0).sum()
            roi = (wins / cnt) * 100
            roi_str = f" | 単回収:{roi:5.1f}%"
        rules.append((lift, top3_r, top2_r, win_r, cnt, name, roi_str))

    # 1. 前走着順は悪いがタイム指数がメンバー上位（隠れ実力馬）
    if "prev1_タイム指数_race_rank" in sub_df.columns:
        add_rule("前走タイム指数がメンバー3位以内", sub_df["prev1_タイム指数_race_rank"] <= 3)
    if "ema5_タイム指数_race_zscore" in sub_df.columns:
        add_rule("近5走タイム指数EMAがZ>=1.0", sub_df["ema5_タイム指数_race_zscore"] >= 1.0)
    if "max_タイム指数" in sub_df.columns and "ema5_タイム指数_race_zscore" in sub_df.columns:
        q75 = sub_df["max_タイム指数"].quantile(0.75)
        add_rule("過去最高タイム指数が上位25%以内（ポテンシャル上位）", sub_df["max_タイム指数"] >= q75)

    # 2. 前走大敗だが上がり3Fはメンバー上位（展開不向き・脚余し）
    if "prev1_上り_race_rank" in sub_df.columns:
        add_rule("前走上がり3Fがメンバー1〜2位", sub_df["prev1_上り_race_rank"] <= 2)
        if "prev1_タイム指数_race_rank" in sub_df.columns:
            add_rule(
                "【複合】前走上がり3位以内 × 前走タイム指数5位以内",
                (sub_df["prev1_上り_race_rank"] <= 3) & (sub_df["prev1_タイム指数_race_rank"] <= 5)
            )

    # 3. 調教評価・陣営コメント・休み明け急上昇
    if "train_eval_num_race_rank" in sub_df.columns:
        add_rule("調教評価がメンバー1〜2位", sub_df["train_eval_num_race_rank"] <= 2)
    if "is_dev_up_after_rest" in sub_df.columns:
        add_rule("休み明け×調子偏差値アップ(is_dev_up_after_rest==1)", sub_df["is_dev_up_after_rest"] == 1)
    if "調子偏差値_race_rank" in sub_df.columns:
        add_rule("今回の調子偏差値がメンバー1〜3位", sub_df["調子偏差値_race_rank"] <= 3)
    if "comment_score_race_zscore" in sub_df.columns:
        add_rule("陣営コメントスコアがメンバー上位(Z>=1.0)", sub_df["comment_score_race_zscore"] >= 1.0)

    # 4. 斤量・馬体重比の恩恵
    if "kinryo_weight_ratio_race_zscore" in sub_df.columns:
        add_rule("斤量/馬体重比がメンバー中で大幅に軽い(Z<=-1.0)", sub_df["kinryo_weight_ratio_race_zscore"] <= -1.0)

    # 5. 展開・ペースバイアス合致
    if "pace_high_advantage" in sub_df.columns:
        q80_p = sub_df["pace_high_advantage"].quantile(0.80)
        if pd.notna(q80_p) and q80_p > 0:
            add_rule("ハイペース恩恵スコア上位20%(展開利大)", sub_df["pace_high_advantage"] >= q80_p)
    if "race_nige_count" in sub_df.columns and "脚質" in sub_df.columns:
        add_rule("単騎逃げ・少頭数先行濃厚(逃げ馬<=1頭 × 脚質:逃/先)", (sub_df["race_nige_count"] <= 1) & (sub_df["脚質"].astype(str).str.contains("逃|先")))
        add_rule("前崩れハイペース濃厚(逃げ馬>=3頭 × 脚質:差/追)", (sub_df["race_nige_count"] >= 3) & (sub_df["脚質"].astype(str).str.contains("差|追")))

    # 6. 馬場・距離適性（隠れ適性）
    if "同条件_馬場指数_race_zscore" in sub_df.columns:
        add_rule("同条件・馬場指数が優秀(Z>=1.0)", sub_df["同条件_馬場指数_race_zscore"] >= 1.0)
    if "同距離_馬場指数_race_zscore" in sub_df.columns:
        add_rule("同距離・馬場指数が優秀(Z>=1.0)", sub_df["同距離_馬場指数_race_zscore"] >= 1.0)

    # 7. 騎手・厩舎勝負気配
    if "jockey_surface_place_rate_race_zscore" in sub_df.columns:
        add_rule("騎手の当コース芝ダ複勝率が突出(Z>=1.2)", sub_df["jockey_surface_place_rate_race_zscore"] >= 1.2)
    if "jockey_trainer_combo_place_rate_race_zscore" in sub_df.columns:
        add_rule("騎手×調教師コンビ複勝率が突出(Z>=1.2)", sub_df["jockey_trainer_combo_place_rate_race_zscore"] >= 1.2)

    # 8. 強力コンボ（穴の黄金パターン候補）
    if {"ema5_タイム指数_race_zscore", "train_eval_num_race_rank"}.issubset(sub_df.columns):
        add_rule(
            "🔥【黄金候補A】近5走タイム指数Z>=0.7 × 調教メンバー3位以内",
            (sub_df["ema5_タイム指数_race_zscore"] >= 0.7) & (sub_df["train_eval_num_race_rank"] <= 3)
        )
    if {"prev1_上り_race_rank", "kinryo_weight_ratio_race_zscore"}.issubset(sub_df.columns):
        add_rule(
            "🔥【黄金候補B】前走上がり3位以内 × 斤量体重比が軽い(Z<=-0.7)",
            (sub_df["prev1_上り_race_rank"] <= 3) & (sub_df["kinryo_weight_ratio_race_zscore"] <= -0.7)
        )
    if {"調子偏差値_race_rank", "jockey_surface_place_rate_race_zscore"}.issubset(sub_df.columns):
        add_rule(
            "🔥【黄金候補C】調子偏差値3位以内 × 騎手コース複勝率Z>=0.8",
            (sub_df["調子偏差値_race_rank"] <= 3) & (sub_df["jockey_surface_place_rate_race_zscore"] >= 0.8)
        )
    if {"同距離_馬場指数_race_zscore", "train_eval_num_race_rank"}.issubset(sub_df.columns):
        add_rule(
            "🔥【黄金候補D】同距離馬場指数Z>=0.8 × 調教メンバー3位以内",
            (sub_df["同距離_馬場指数_race_zscore"] >= 0.8) & (sub_df["train_eval_num_race_rank"] <= 3)
        )

    rules.sort(key=lambda x: x[0], reverse=True)
    return rules


def main():
    print("⏳ ml_target_data.csv のヘッダーを確認中...")
    all_cols = pd.read_csv(CSV_PATH, nrows=1).columns.tolist()
    use_cols = [c for c in TARGET_COLS if c in all_cols]
    print(f"📥 全{len(all_cols)}列のうち、穴馬解析用の重要{len(use_cols)}列を高速ロード中...")

    df = pd.read_csv(CSV_PATH, usecols=use_cols, dtype={"race_id": str}, low_memory=False)
    df["race_id"] = df["race_id"].astype(str).str.zfill(12)
    df["馬番_int"] = pd.to_numeric(df["馬番"], errors="coerce")
    df["rank_num"] = pd.to_numeric(df["rank_num"], errors="coerce")
    df = df.dropna(subset=["rank_num"]).copy()

    df, has_odds = try_merge_odds(df)
    df["category"] = classify_category(df)
    df = df[df["category"] != "除外"].copy()

    lines = []
    lines.append("==================================================================")
    lines.append("📊 勝ちぱかくん 穴馬激走要因・徹底解剖レポート")
    lines.append("==================================================================")
    lines.append(f"総検証データ行数(新馬・障害除く): {len(df):,} 頭 / レース数: {df['race_id'].nunique():,} R")
    lines.append(f"外部オッズ・人気データ結合: {'あり（単勝人気・回収率ベースも集計）' if has_odds else 'なし（前走凡走＝世間の盲点ベースで集計）'}")
    lines.append("")

    # 穴馬母集団の定義：
    # オッズがある場合は「6番人気以下 または 単勝15倍以上」
    # オッズがない場合は「前走6着以下（prev1_rank_num >= 6）の巻き返し激走（一般ファンが見捨てるゾーン）」
    if has_odds and "単勝人気" in df.columns and df["単勝人気"].notna().sum() > 1000:
        ana_mask = (df["単勝人気"] >= 6) | (df.get("単勝オッズ", pd.Series(0, index=df.index)) >= 15.0)
        ana_def_str = "【単勝6番人気以下 または 単勝15倍以上】"
    else:
        df["prev1_rank_num"] = pd.to_numeric(df["prev1_rank_num"], errors="coerce")
        ana_mask = df["prev1_rank_num"] >= 6
        ana_def_str = "【前走6着以下からの巻き返し（世間が軽視する盲点ゾーン）】"

    ana_all = df[ana_mask].copy()
    lines.append(f"🎯 穴馬候補の定義: {ana_def_str} (対象: {len(ana_all):,} 頭)")
    lines.append("")

    # 1. 数値特徴量の「激走馬 vs 凡走馬」平均Zスコア差ランキング（全体）
    num_cols = [
        c for c in use_cols
        if c not in ["race_id", "date", "condition", "race_name", "馬名", "性齢", "脚質", "調教評価", "rank_num"]
        and pd.api.types.is_numeric_dtype(ana_all[c])
    ]
    hit_ana = ana_all[ana_all["rank_num"] <= 3]
    miss_ana = ana_all[ana_all["rank_num"] >= 4]

    diffs = []
    for c in num_cols:
        std_v = ana_all[c].std()
        if pd.isna(std_v) or std_v == 0:
            continue
        effect_size = (hit_ana[c].mean() - miss_ana[c].mean()) / std_v
        diffs.append((abs(effect_size), effect_size, c, hit_ana[c].mean(), miss_ana[c].mean()))
    diffs.sort(key=lambda x: x[0], reverse=True)

    lines.append("■ 1. 穴馬が『3着以内に激走した時』と『負けた時』で最も差が出る特徴量 TOP20")
    lines.append("  (※効果量がプラス＝数値が大きいほど激走 / マイナス＝数値が小さい・順位が上位ほど激走)")
    for idx, (_, eff, col, m_hit, m_miss) in enumerate(diffs[:20], 1):
        direction = "⬆高いほど激走" if eff > 0 else "⬇小さい(上位)ほど激走"
        lines.append(f"  {idx:02d}位: {col:<42s} | 差(効果量): {eff:+.3f} ({direction}) [激走平均:{m_hit:.2f} / 凡走平均:{m_miss:.2f}]")
    lines.append("")

    # 2. カテゴリー別の激走条件ランキング
    for cat in sorted(ana_all["category"].unique()):
        sub = ana_all[ana_all["category"] == cat]
        if len(sub) < 500:
            continue
        base_win = (sub["rank_num"] == 1).mean() * 100
        base_top2 = (sub["rank_num"] <= 2).mean() * 100
        base_top3 = (sub["rank_num"] <= 3).mean() * 100

        lines.append("------------------------------------------------------------------")
        lines.append(f"■ カテゴリー別解析: 【{cat}】 (対象穴候補: {len(sub):,}頭)")
        lines.append(f"  ベースライン確率 -> 勝率: {base_win:.2f}% | 連対率: {base_top2:.2f}% | 3着内率: {base_top3:.2f}%")
        lines.append("  ▼ 激走リフト値（通常より何倍馬券に絡みやすいか）上位条件:")

        rules = evaluate_rules(sub, base_top3, has_odds)
        for r_idx, (lift, top3_r, top2_r, win_r, cnt, r_name, roi_s) in enumerate(rules[:12], 1):
            lines.append(
                f"    {r_idx:02d}. [倍率:×{lift:.2f}倍] {r_name}\n"
                f"        -> 勝率:{win_r:4.1f}% | 連対率:{top2_r:4.1f}% | 3着内率:{top3_r:4.1f}% (該当:{cnt:,}頭){roi_s}"
            )
        lines.append("")

    report_text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\n✅ 解析完了！結果を '{REPORT_PATH}' に保存しました。このテキストをチャットに貼ってください。")


if __name__ == "__main__":
    main()