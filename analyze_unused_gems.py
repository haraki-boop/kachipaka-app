import os
import re
import glob
import numpy as np
import pandas as pd

CSV_PATH = "ml_target_data.csv"
MODEL_PATH = "keiba_ai_model.pkl"
OUT_PATH = "unused_gems_report.txt"

def extract_used_features(model_path):
    """keiba_ai_model.pkl から Python が実際に使っている350特徴量を厳密に抽出"""
    if not os.path.exists(model_path):
        return set()
    with open(model_path, "rb") as f:
        raw = f.read()
    m = re.search(b"feature_names=([^\n]+)", raw)
    if not m:
        return set()
    # LightGBM内部のUTF-8文字列を復元
    feat_bytes = m.group(1).strip()
    feats = [x.decode("utf-8", errors="ignore") for x in feat_bytes.split(b" ")]
    return set(feats)

def try_merge_odds(df):
    candidates = [
        f for f in glob.glob("*.csv")
        if os.path.basename(f) not in ["ml_target_data.csv", "future_races.csv", "prediction_history.csv"]
    ]
    for path in candidates:
        try:
            header = pd.read_csv(path, nrows=1, encoding="utf-8-sig").columns.tolist()
            enc = "utf-8-sig"
        except Exception:
            try:
                header = pd.read_csv(path, nrows=1, encoding="cp932").columns.tolist()
                enc = "cp932"
            except Exception:
                continue
        odds_col = next((c for c in header if c in ["オッズ", "単勝", "単勝オッズ", "odds"]), None)
        pop_col = next((c for c in header if c in ["人気", "単勝人気", "popularity"]), None)
        if "race_id" in header and "馬番" in header and (odds_col or pop_col):
            use_c = ["race_id", "馬番"] + [c for c in [odds_col, pop_col] if c]
            sub = pd.read_csv(path, usecols=use_c, dtype={"race_id": str, "馬番": str}, encoding=enc)
            sub["race_id"] = sub["race_id"].astype(str).str.zfill(12)
            sub["馬番_int"] = pd.to_numeric(sub["馬番"], errors="coerce")
            sub = sub.dropna(subset=["馬番_int"]).drop_duplicates(subset=["race_id", "馬番_int"])
            if odds_col:
                sub["単勝オッズ"] = pd.to_numeric(sub[odds_col], errors="coerce")
            if pop_col:
                sub["単勝人気"] = pd.to_numeric(sub[pop_col], errors="coerce")
            keep = ["race_id", "馬番_int"] + [c for c in ["単勝オッズ", "単勝人気"] if c in sub.columns]
            return df.merge(sub[keep], on=["race_id", "馬番_int"], how="left"), True
    return df, False

def classify_category(df):
    r_name = df["race_name"].fillna("").astype(str)
    seirei = df["性齢"].fillna("").astype(str)
    age = pd.to_numeric(seirei.str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    is_shinba = r_name.str.contains("新馬|障害")
    is_graded = r_name.str.contains("G1|G2|G3|GI|GII|GIII|記念|杯")
    cat = np.where(
        is_shinba, "除外",
        np.where(
            r_name.str.contains("2歳") | (age == 2), "1_2歳戦",
            np.where(
                (r_name.str.contains("3歳") & ~r_name.str.contains("3歳以上|3歳上")) | ((age == 3) & ~is_graded),
                "2_3歳戦", "3_古馬戦"
            )
        )
    )
    return np.where((cat != "除外") & is_graded, "4_重賞・格上特別", cat)

def main():
    used_feats = extract_used_features(MODEL_PATH)
    all_cols = pd.read_csv(CSV_PATH, nrows=1).columns.tolist()
    meta_cols = {"race_id", "date", "date_parsed", "condition", "race_name", "枠番", "馬番", "馬名", "性齢", "斤量", "騎手", "脚質", "調教評価", "rank_num"}

    # Pythonモデルが「使っていない」全特徴量を特定
    unused_cols = [c for c in all_cols if (c not in used_feats) and (c not in meta_cols)]
    print(f"✅ 全{len(all_cols)}列 | Python使用:{len(used_feats)}列 | Python完全未使用:{len(unused_cols)}列")

    load_cols = ["race_id", "race_name", "馬番", "性齢", "rank_num", "prev1_rank_num"] + [c for c in unused_cols if c != "prev1_rank_num"]
    print(f"📥 未使用特徴量 {len(unused_cols)} 列を一括スキャン中...")
    df = pd.read_csv(CSV_PATH, usecols=list(dict.fromkeys(load_cols)), dtype={"race_id": str}, low_memory=False)
    df["race_id"] = df["race_id"].astype(str).str.zfill(12)
    df["馬番_int"] = pd.to_numeric(df["馬番"], errors="coerce")
    df["rank_num"] = pd.to_numeric(df["rank_num"], errors="coerce")
    df = df.dropna(subset=["rank_num"]).copy()

    df, has_odds = try_merge_odds(df)
    df["category"] = classify_category(df)
    df = df[df["category"] != "除外"].copy()

    if has_odds and "単勝人気" in df.columns:
        ana_mask = (df["単勝人気"] >= 6) | (df.get("単勝オッズ", pd.Series(0, index=df.index)) >= 15.0)
    else:
        ana_mask = pd.to_numeric(df["prev1_rank_num"], errors="coerce") >= 6

    ana = df[ana_mask].copy()
    hit = ana[ana["rank_num"] <= 3]
    miss = ana[ana["rank_num"] >= 4]

    lines = []
    lines.append("==================================================================")
    lines.append("💎 Pythonモデル完全未使用（二重評価ゼロ）の『穴馬激走お宝特徴量』レポート")
    lines.append("==================================================================")
    lines.append(f"全カラム:{len(all_cols)} | モデル使用:{len(used_feats)} | 完全未使用:{len(unused_cols)}")
    lines.append(f"検証穴馬母数（6番人気以下 or 15倍以上）: {len(ana):,} 頭")
    lines.append("")

    # 1. 未使用特徴量の効果量TOP30
    eff_list = []
    num_unused = [c for c in unused_cols if c in ana.columns and pd.api.types.is_numeric_dtype(ana[c])]
    for c in num_unused:
        sd = ana[c].std()
        if pd.isna(sd) or sd == 0:
            continue
        eff = (hit[c].mean() - miss[c].mean()) / sd
        eff_list.append((abs(eff), eff, c, hit[c].mean(), miss[c].mean()))
    eff_list.sort(key=lambda x: x[0], reverse=True)

    lines.append("■ 1. Pythonが見ていない『穴馬激走シグナル』効果量 TOP25（全体）")
    for i, (_, eff, col, mh, mm) in enumerate(eff_list[:25], 1):
        d_str = "⬆大で激走" if eff > 0 else "⬇小(上位)で激走"
        lines.append(f"  {i:02d}位: {col:<44s} | 効果量:{eff:+.3f} ({d_str}) [激走:{mh:.2f} / 凡走:{mm:.2f}]")
    lines.append("")

    # 2. 各区分で「上位15%閾値」に入ったときの3着内リフト＆回収率ランキング（未使用特徴量のみ）
    top_candidates = [x[2] for x in eff_list[:60]]
    for cat in sorted(ana["category"].unique()):
        sub = ana[ana["category"] == cat]
        base_top2 = (sub["rank_num"] <= 2).mean() * 100
        base_top3 = (sub["rank_num"] <= 3).mean() * 100
        lines.append("------------------------------------------------------------------")
        lines.append(f"■ 区分別・未使用お宝単体トリガー TOP10: 【{cat}】 (基準 連対:{base_top2:.1f}% / 3着内:{base_top3:.1f}%)")

        cat_res = []
        for _, eff, col, _, _ in eff_list[:80]:
            s_col = sub[col].dropna()
            if len(s_col) < 300:
                continue
            if eff > 0:
                th = s_col.quantile(0.85)
                m = sub[col] >= th
                cond_s = f"{col} >= {th:.2f}"
            else:
                th = s_col.quantile(0.15)
                m = sub[col] <= th
                cond_s = f"{col} <= {th:.2f}"
            cnt = int(m.sum())
            if cnt < 80 or cnt > len(sub) * 0.40:
                continue
            t_df = sub[m]
            w_r = (t_df["rank_num"] == 1).mean() * 100
            t2_r = (t_df["rank_num"] <= 2).mean() * 100
            t3_r = (t_df["rank_num"] <= 3).mean() * 100
            lift = t3_r / base_top3 if base_top3 > 0 else 0
            roi = (t_df[t_df["rank_num"] == 1]["単勝オッズ"].fillna(0).sum() / cnt * 100) if (has_odds and "単勝オッズ" in t_df.columns) else 0.0
            cat_res.append((lift, t3_r, t2_r, w_r, roi, cnt, cond_s))

        cat_res.sort(key=lambda x: (x[0], x[4]), reverse=True)
        for idx, (lift, t3, t2, wr, roi, cnt, cs) in enumerate(cat_res[:10], 1):
            lines.append(f"  {idx:02d}. [×{lift:.2f}倍] {cs:<46s} -> 連対:{t2:4.1f}% | 3着内:{t3:4.1f}% | 単回収:{roi:5.1f}% ({cnt:,}頭)")
        lines.append("")

    txt = "\n".join(lines)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print(f"\n✅ 出力完了: {OUT_PATH}")

if __name__ == "__main__":
    main()