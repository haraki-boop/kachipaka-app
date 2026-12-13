import os
import re
import json
import time
import joblib
import pandas as pd
import numpy as np
import unicodedata
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import List

# ==========================================
# 🎨 アプリの基本設定 & スタイル定義
# ==========================================
st.set_page_config(
    page_title="AI予想 勝ちぱかくん (全685列検証済：軸安定 × ▲△注中穴・波乱強化)",
    page_icon="logo.png",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #e0f7fa 0%, #ffffff 100%); }
    .block-container { padding-top: 3.2rem; padding-bottom: 2rem; }
    .section-header { font-size: 1.45rem; font-weight: bold; color: #2c3e50; margin: 1.2rem 0; border-bottom: 2px solid #ecf0f1; padding-bottom: 6px; }
    .kachi-table { width: 100%; border-collapse: collapse; background-color: #ffffff; white-space: nowrap; font-size: 14.5px; }
    .kachi-table th { padding: 10px 7px; text-align: center; background: #f8f9fa; border-bottom: 2px solid #dee2e6; font-size: 14.5px; font-weight: bold; }
    .kachi-table td { padding: 8px 7px; text-align: center; border-bottom: 1px solid #f1f3f5; font-size: 14.5px; }
    
    .badge-mark { color: #fff; padding: 4px 9px; border-radius: 6px; font-weight: bold; display: inline-block; min-width: 42px; font-size: 14px; }
    .badge-honmei { background: #e74c3c; } .badge-taikou { background: #3498db; }
    .badge-tana { background: #2ecc71; } .badge-renka { background: #f39c12; }
    .badge-chuu { background: #e67e22; } .badge-keshi { background: #e0e0e0; color: #7f8c8d; }
    
    .kyaku-badge { background: #eef2f7; color: #34495e; padding: 3px 7px; border-radius: 4px; font-size: 12.5px; font-weight: bold; }
    .ana-trigger-badge { background: #fff3e0; color: #d35400; border: 1px solid #f39c12; padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: bold; display: inline-block; margin: 1px; }

    .multiplier-up { color: #e74c3c; font-weight: bold; }
    .multiplier-down { color: #3498db; font-weight: bold; }
    .multiplier-flat { color: #7f8c8d; }

    .sense-card { background-color: #ffffff; border-left: 6px solid #8e44ad; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
    .sense-title { font-size: 1.2rem; font-weight: bold; color: #8e44ad; margin-bottom: 8px; }
    .ev-banner-a { background: #fff5f5; border-left: 6px solid #e74c3c; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px; }
    .ev-banner-b { background: #f0f9ff; border-left: 6px solid #2980b9; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px; }
    .ev-banner-c { background: #f8f9fa; border-left: 6px solid #95a5a6; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px; }

    .gemini-view-card { background-color: #f0f8ff; border-left: 5px solid #3498db; padding: 16px 20px; border-radius: 5px; margin-bottom: 20px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
    .gemini-view-title { color: #2980b9; font-size: 1.2rem; font-weight: bold; margin-bottom: 8px; }
    .gemini-view-text { font-size: 15px; color: #333; line-height: 1.6; margin: 0; }
    
    .age2-badge { background-color: #16a085; color: white; padding: 3px 8px; border-radius: 4px; font-size: 13px; font-weight: bold; margin-left: 8px; vertical-align: middle; }
    .age3-badge { background-color: #8e44ad; color: white; padding: 3px 8px; border-radius: 4px; font-size: 13px; font-weight: bold; margin-left: 8px; vertical-align: middle; }
    .old-badge { background-color: #2980b9; color: white; padding: 3px 8px; border-radius: 4px; font-size: 13px; font-weight: bold; margin-left: 8px; vertical-align: middle; }

    div.stButton > button { background: linear-gradient(135deg, #3498db 0%, #2980b9 100%); color: white; border: none; border-radius: 6px; padding: 10px 24px; font-weight: bold; font-size: 16px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); transition: all 0.3s ease; }
    div.stButton > button:hover { background: linear-gradient(135deg, #2980b9 0%, #1f618d 100%); box-shadow: 0 6px 8px rgba(0,0,0,0.15); transform: translateY(-2px); }
</style>
""", unsafe_allow_html=True)

if 'selected_race_id' not in st.session_state:
    st.session_state['selected_race_id'] = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
FUTURE_CSV = os.path.join(BASE_DIR, "future_races.csv")
CACHE_FILE = os.path.join(BASE_DIR, "app_cache.pkl")
RESULTS_STORE_FILE = os.path.join(BASE_DIR, "gemini_saved_results.json")
LOGO_FILE = os.path.join(BASE_DIR, "logo.png")

# ==========================================
# 📊 Pydanticによる係数出力スキーマ
# ==========================================
class HorseCoefficient(BaseModel):
    馬名: str = Field(description="評価対象の馬名（データと完全一致）")
    補正係数: float = Field(
        ge=0.80, le=1.50,
        description="Python未使用の統計特注シグナル・展開利・調教・前走文脈・斤量に基づく乗算倍率（0.80〜1.50）。"
    )
    短評: str = Field(
        description="計算内訳（例: 基準1.00 +隠れ格上賞金0.09 +展開利0.10 +調教加速0.06 = 1.25）と根拠。※『本命』『◯』『注』『穴馬』等の印・人気用語は禁止。"
    )

class RaceCoefficientResult(BaseModel):
    summary: str = Field(
        description="レースの展開想定（単騎逃げ・ハイペース等）と、Python未評価の統計特注シグナル（時計・賞金格・着順乖離・条件替わり・舞台職人騎手等）および調教気配から浮上した注目馬の解説（250文字以内）。※印記号や人気・オッズ用語は禁止。"
    )
    coefficients: List[HorseCoefficient] = Field(
        description="出走全頭分の補正係数リスト（全頭必須・欠落厳禁）"
    )

# ==========================================
# 🧠 システムプロンプト（展開利・前走大敗巻き返し・条件替わり統合版）
# ==========================================
base_system_instruction = """
# 役割定義
あなたは機械学習モデル（Python・選抜350特徴量）が算出した基礎勝率に対し、**Pythonモデルが未使用の残り321特徴量から発掘された『統計特注シグナル』**と、**『レースの展開利（単騎逃げ・ハイペース等）・調教ラップ変化・前走文脈・斤量変化』**を統合して補正倍率を算出する定量トラックマンAIです。
本システムでは◎・◯の軸バランスを維持しつつ、▲・△・注の穴強化スコアおよび補正係数（最大1.50）で中穴〜高配当候補を浮上させます。

# 【絶対厳守ルール】
1. **二重評価の禁止**: 枠番・脚質・開催日に対する固定バイアス加点は禁止（±0.00扱い）。一方で『Python未評価シグナル（💎印）』と『メンバー構成から導かれるレース固有の展開利（単騎逃げ・ハイペース等）』は積極的に評価へ反映せよ。
2. **人気・オッズ推測の禁止**: 人気・オッズは非公開。「人気薄」「中穴」「妙味」等の言葉は使用禁止。
3. **印の自己宣言禁止**: 最終印（◎◯▲△注・消）はシステム側で決定するため、短評やsummaryに「本命」「◯」「注」等の印宣言を書かないこと。
4. **加減算の一致と無根拠加点の禁止**: 短評の加減算合計と `補正係数` を一致させること。

# 【補正係数の計算基準】（基準値 1.00 / 範囲 0.80 〜 1.50）
補正係数 = 1.00 + (①Python未評価の統計シグナル) + (②レース展開利・調教ラップ変化) + (③前走文脈・斤量変化)

## ① Python未評価の統計シグナル
- `💎【隠れ時計上位】`（近5/10/20走タイム指数上位 または 前走タイム指数3位以内）: +0.06 〜 +0.13
- `💎【前走大敗×隠れ時計上位】`（前走6着以下でもタイム指数Z>=0.45 または 前走指数4位以内。着順負けで嫌われやすい巻き返し候補）: +0.07 〜 +0.14
- `💎【着順乖離・隠れ好走】`（前走6着以下でもタイム指数Z>=0.30）: +0.06 〜 +0.12
- `💎【条件替わりショック】`（距離短縮・延長や芝ダ替わり等で今回の距離区分適性が高い馬）: +0.07 〜 +0.14
- `💎【隠れ格上・賞金上位】`（近3/10/20走の平均獲得賞金比がメンバー上位）: +0.06 〜 +0.12
- `💎【コース/舞台職人騎手】`（当コース芝ダ複勝率Z上位 または 当競馬場複勝率Z上位）: +0.06 〜 +0.11
- `💎【時計×末脚コンボ】`（前走指数5位以内×前走上がり3位以内）: +0.06 〜 +0.11
- `💎【前走善戦×安定複勝】` / `💎【特注適性】`: +0.04 〜 +0.09
※複数シグナル重複時は最大 +0.28 まで合算可。

## ② レース展開利（ペースバイアス）＆ 調教ラップ・気配
- **単騎逃げ（逃げ馬が1頭のみ）の逃げ・好位馬** または **先行馬過多でハイペース濃厚な展開の差し・追込馬**: **+0.08 〜 +0.15**（展開利として明示可）
- `🔥【極限加速】` または 評価Aかつ鋭い加速: +0.05 〜 +0.10
- 明確な加速 (`差: -0.2s以下`): +0.03 〜 +0.06
- 減速 (`明確な失速`): -0.03 〜 -0.08

## ③ 前走の展開不利・間隔・斤量
- 明確な展開不利・進路ロスがありながら小差または指数優秀: +0.05 〜 +0.10
- `【減量恩恵】`/`【ハンデ最軽量】`: +0.03 〜 +0.07
- `【59kg以上の酷量】`/`【急激な重量増】`: -0.04 〜 -0.09
"""

age2_addon = """
# 【適用モード：2歳戦モード】
- 2歳戦は『ema20/ema5タイム指数上位』『前走タイム指数5位以内 × 前走上がり3位以内』『前走大敗×隠れ時計上位』が激走の核。該当馬に調教加速や展開利が伴えば +0.12 〜 +0.25 まで積極的に引き上げよ。
"""

age3_addon = """
# 【適用モード：3歳戦モード】
- 3歳戦は『ema5/ema10タイム指数Z>=0.52』『同条件馬場指数Z>=1.0』『前走大敗×隠れ時計上位』『条件替わりショック』『前走5着以内の善戦馬』を厚く評価せよ。
"""

old_horse_addon = """
# 【適用モード：古馬・重賞モード】
- 古馬戦・重賞では『💎隠れ格上・賞金上位』『💎前走大敗×隠れ時計上位』『💎条件替わりショック』『💎コース/舞台職人騎手』および単騎逃げ・ハイペース展開利を重視せよ。
"""

# ==========================================
# 💾 保存・読込ヘルパー関数
# ==========================================
def load_saved_results():
    if os.path.exists(RESULTS_STORE_FILE):
        try:
            with open(RESULTS_STORE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}

def save_race_result(race_id, payload):
    all_res = load_saved_results()
    all_res[str(race_id)] = payload
    with open(RESULTS_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)

# ==========================================
# 🔧 前処理・確率・統計トリガー算出ヘルパー関数
# ==========================================
def is_excluded_race(race_name, surface=""):
    r_str = str(race_name)
    s_str = str(surface)
    return ("新馬" in r_str) or ("障害" in r_str) or (s_str == "障")

def detect_race_category(race_name, df_race):
    r_str = str(race_name)
    is_graded = any(g in r_str for g in ["G1", "G2", "G3", "GI", "GII", "GIII"]) or any(
        kw in r_str for kw in ["記念", "杯", "ステイヤーズ", "チャンピオンズ", "ジャパンC", "キャピタル", "京都2歳"]
    )
    max_age = 0
    if df_race is not None and 'age' in df_race.columns and df_race['age'].notna().any():
        try:
            max_age = int(pd.to_numeric(df_race['age'], errors='coerce').max())
        except Exception:
            max_age = 0

    if "2歳" in r_str or max_age == 2:
        return "2歳戦", "2歳戦モード", age2_addon, "age2-badge", is_graded
    elif ("3歳" in r_str and "3歳以上" not in r_str and "3歳上" not in r_str) or max_age == 3:
        return "3歳戦", "3歳戦モード", age3_addon, "age3-badge", is_graded
    else:
        label = "古馬・重賞モード" if is_graded else "古馬戦モード"
        return "古馬戦", label, old_horse_addon, "old-badge", is_graded

def compute_quinella_probs(probs_array):
    p = np.array(probs_array, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])
    p = np.clip(p, 1e-6, None)
    s = p.sum()
    p_norm = p / s if s > 0 else np.ones(n) / n
    q_probs = np.zeros(n)
    for i in range(n):
        second_prob = 0.0
        for j in range(n):
            if i == j:
                continue
            denom = 1.0 - p_norm[j]
            if denom > 1e-6:
                second_prob += p_norm[j] * (p_norm[i] / denom)
        q_probs[i] = min(0.99, p_norm[i] + second_prob)
    return q_probs

def calc_axis_confidence(final_prob, final_quinella_prob, coeff, stat_score=0.0):
    p_win = max(0.0, float(final_prob or 0.0)) * 100.0
    p_q = max(0.0, float(final_quinella_prob or 0.0)) * 100.0
    mult = float(coeff or 1.0)
    st_sc = max(0.0, float(stat_score or 0.0))

    # 印による固定加点・キャップは使わず、数値差がそのまま反映されるよう天井付近を緩やかに圧縮
    raw = (
        (p_q * 1.15)
        + (p_win * 0.65)
        + max(0.0, mult - 1.0) * 55.0
        + min(16.0, st_sc * 1.8)
        + 8.0
    )
    if raw <= 80.0:
        score = raw
    else:
        # 80点超は100点に張り付きすぎないよう対数・指数で緩やかに伸ばす
        score = 80.0 + 20.0 * (1.0 - np.exp(-(raw - 80.0) / 28.0))
    return int(round(np.clip(score, 5.0, 99.0)))

def get_confidence_rank_label(score):
    s = int(score or 0)
    if s >= 75:
        return "高信頼"
    if s >= 55:
        return "中堅"
    return "波乱・穴含み"


def clean_name(text):
    if pd.isna(text):
        return ""
    s = unicodedata.normalize('NFKC', str(text))
    return re.sub(r'[\s・･.\-ー_]+', '', s).strip().upper()

def format_umaban(m_val, placeholder="未定"):
    if pd.isna(m_val):
        return placeholder
    s = str(m_val).strip()
    if s in ["", "nan", "NaN", "-", "None"]:
        return placeholder
    try:
        n = int(float(s))
        if n >= 90 or n <= 0:
            return placeholder
        return f"{n:02d}"
    except Exception:
        return placeholder

def format_waku(w_val):
    if pd.isna(w_val):
        return "-"
    s = str(w_val).strip()
    if s in ["", "nan", "NaN", "-", "None"]:
        return "-"
    try:
        n = int(float(s))
        if n >= 90 or n <= 0:
            return "-"
        return f"{n}"
    except Exception:
        return "-"

def get_badge_class(mark):
    if pd.isna(mark):
        return "badge-keshi"
    if "◎" in mark:
        return "badge-honmei"
    elif "◯" in mark:
        return "badge-taikou"
    elif "▲" in mark:
        return "badge-tana"
    elif "△" in mark:
        return "badge-renka"
    elif "注" in mark:
        return "badge-chuu"
    return "badge-keshi"

def normalize_kyakushitsu(k_str):
    k = str(k_str).strip()
    if pd.isna(k_str) or k in ['nan', 'NaN', 'None', '', '-']:
        return "不明"
    if "大" in k or "逃" in k:
        return "逃げ"
    if "先" in k:
        return "先行"
    if "差" in k:
        return "差し"
    if "追" in k:
        return "追込"
    if "マ" in k or "自" in k:
        return "自在"
    return "不明"

def parse_training_lap_stats(t_str, race_name, hyoka_str=None):
    hyoka_tag = ""
    if hyoka_str is not None and pd.notna(hyoka_str):
        h_clean = str(hyoka_str).strip()
        if h_clean not in ["", "nan", "NaN", "-"]:
            hyoka_tag = f"[評価:{h_clean}] "

    if not t_str or pd.isna(t_str) or str(t_str).strip() in ['-', 'nan', 'NaN', '']:
        return f"{hyoka_tag}調教データなし"
    
    s = str(t_str).strip()
    paren_vals = [float(x) for x in re.findall(r'\((\d+\.?\d*)\)', s)]
    outside_vals = [float(x) for x in re.findall(r'(?<!\()\b\d+\.?\d*\b(?!\))', s)]
    if not outside_vals:
        return f"{hyoka_tag}調教データなし"
    
    total_time = outside_vals[0]
    final_1f = paren_vals[-1] if paren_vals else outside_vals[-1]
    has_2f_split = any(21.0 <= v <= 32.0 for v in paren_vals)
    is_hanro = not (has_2f_split or total_time >= 75.0)
    course_type = "坂路" if is_hanro else "ウッド/CW"
    
    penultimate_1f = None
    last_3f = 99.9
    if is_hanro:
        if len(paren_vals) >= 2 and paren_vals[-2] < 20.0:
            penultimate_1f = round(paren_vals[-2], 1)
        elif len(outside_vals) >= 3 and 21.0 <= outside_vals[-2] <= 32.0:
            penultimate_1f = round(outside_vals[-2] - final_1f, 1)
    else:
        two_f_list = [v for v in paren_vals[:-1] if 21.0 <= v <= 32.0]
        if two_f_list:
            penultimate_1f = round(two_f_list[-1] - final_1f, 1)
        three_f_list = [v for v in outside_vals if 33.0 <= v <= 43.0]
        if three_f_list:
            last_3f = three_f_list[-1]
            
    if penultimate_1f is not None and penultimate_1f > 0:
        diff = round(final_1f - penultimate_1f, 1)
        is_extreme = False
        is_good_accel = False
        r_name_str = str(race_name)
        if "未勝利" in r_name_str:
            w_ex_3f, w_ex_1f, w_ex_diff = 38.0, 11.7, -0.4
            w_gd_3f, w_gd_1f, w_gd_diff = 38.8, 12.0, -0.2
            h_ex_tt, h_ex_1f, h_ex_diff = 54.0, 12.3, -0.3
            h_gd_tt, h_gd_1f, h_gd_diff = 55.0, 12.6, -0.2
        elif "1勝クラス" in r_name_str:
            w_ex_3f, w_ex_1f, w_ex_diff = 37.6, 11.6, -0.4
            w_gd_3f, w_gd_1f, w_gd_diff = 38.4, 11.9, -0.2
            h_ex_tt, h_ex_1f, h_ex_diff = 53.5, 12.2, -0.3
            h_gd_tt, h_gd_1f, h_gd_diff = 54.5, 12.5, -0.2
        else:
            w_ex_3f, w_ex_1f, w_ex_diff = 37.2, 11.4, -0.4
            w_gd_3f, w_gd_1f, w_gd_diff = 38.0, 11.7, -0.2
            h_ex_tt, h_ex_1f, h_ex_diff = 53.0, 12.0, -0.3
            h_gd_tt, h_gd_1f, h_gd_diff = 54.0, 12.3, -0.2
            
        if is_hanro:
            if total_time <= h_ex_tt and final_1f <= h_ex_1f and diff <= h_ex_diff:
                is_extreme = True
            elif total_time <= h_gd_tt and final_1f <= h_gd_1f and diff <= h_gd_diff:
                is_good_accel = True
            is_decel = (diff >= 0.4) or (final_1f >= 13.0 and diff > 0.0)
        else:
            if last_3f <= w_ex_3f and final_1f <= w_ex_1f and diff <= w_ex_diff:
                is_extreme = True
            elif last_3f <= w_gd_3f and final_1f <= w_gd_1f and diff <= w_gd_diff:
                is_good_accel = True
            is_decel = (diff >= 0.4) or (final_1f >= 12.6 and diff > 0.0)
        
        if is_extreme:
            gear_tag = " 🔥【極限加速】"
            status = f"極限加速({diff:+.1f}s)"
        elif is_good_accel:
            gear_tag = ""
            status = f"加速({diff:+.1f}s)"
        elif is_decel:
            gear_tag = ""
            status = f"減速({diff:+.1f}s)"
        else:
            gear_tag = ""
            status = f"維持({diff:+.1f}s)"
        
        if is_hanro:
            return f"{hyoka_tag}[{course_type}] 全体:{total_time:.1f}s 終い:{final_1f:.1f}s (差:{diff:+.1f}s, {status}){gear_tag}"
        else:
            three_f_str = f"3F:{last_3f:.1f}s " if last_3f < 99.0 else ""
            return f"{hyoka_tag}[{course_type}] {three_f_str}終い:{final_1f:.1f}s (差:{diff:+.1f}s, {status}){gear_tag}"
    else:
        return f"{hyoka_tag}[{course_type}] 全体:{total_time:.1f}s 終い:{final_1f:.1f}s"

def get_training_accel_bonus(t_str, race_name):
    summary = parse_training_lap_stats(t_str, race_name)
    if "🔥【極限加速】" in summary:
        return 4.0
    if "加速(" in summary:
        return 2.0
    return 0.0

def parse_past_race_stats(order_str, passage_str, agari_str, agari_rank=None, past_tousuu=None, interval_str=""):
    if pd.isna(order_str) or str(order_str).strip() in ['-', 'nan', 'NaN', '']:
        return "前走データなし ⚠️【休養明け/初出走】"
    pass_clean = str(passage_str).strip()
    if re.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$', pass_clean):
        dt = pd.to_datetime(pass_clean, errors='coerce')
        if pd.notna(dt):
            m, d, h, mn, s = dt.month, dt.day, dt.hour, dt.minute, dt.second
            pass_clean = "-".join([str(x) for x in [m, d, h, mn, s] if x > 0])
    try:
        t_val = int(float(str(past_tousuu)))
        t_text = f"{t_val}頭立て / "
    except Exception:
        t_text = ""
    agari_rank_text = ""
    try:
        if pd.notna(agari_rank) and str(agari_rank).strip() not in ["", "nan", "NaN", "-"]:
            ar_val = int(float(str(agari_rank)))
            if ar_val > 0:
                agari_rank_text = f" (上がり{ar_val}位)"
    except Exception:
        pass
    i_info = f"[{interval_str}] " if interval_str and str(interval_str) not in ['nan', 'NaN', ''] else ""
    return f"{i_info}着順:{order_str} ({t_text}通過:{pass_clean} / 上がり3F:{agari_str}{agari_rank_text})"

def format_weight_analysis(kinryo_val, min_w, max_w, has_weight_gap, past1_w=None, order_str=""):
    tags = []
    is_good_prev = str(order_str).strip() in ['1', '2', '1着', '2着']
    try:
        if pd.notna(past1_w) and str(past1_w).strip() not in ["", "nan"]:
            diff_p1 = round(kinryo_val - float(past1_w), 1)
            if diff_p1 <= -2.0:
                tags.append(f"【前走比 {diff_p1:+.1f}kg: 減量恩恵】")
            elif diff_p1 >= 3.0 and not is_good_prev:
                tags.append("【急激な重量増】")
    except Exception:
        pass
    if has_weight_gap:
        if kinryo_val >= 59.0:
            tags.append("【59kg以上の酷量】")
        elif kinryo_val == min_w and (max_w - min_w) >= 3.0:
            tags.append("【ハンデ最軽量】")
    return f"斤量:{kinryo_val:.1f}kg " + " ".join(tags)

def sanitize_comment_by_mark(text, final_mark):
    t = str(text or "").strip()
    for old_w, new_w in [
        ("Gemini本命(◯)", "上位評価"), ("Gemini本命（◯）", "上位評価"),
        ("Gemini本命", "高評価"), ("◯候補", "好評価")
    ]:
        t = t.replace(old_w, new_w)
    if final_mark == '消':
        for ng_w in ["激走穴馬", "激走候補", "本命候補", "中心視", "大抜擢"]:
            t = t.replace(ng_w, "評価留保")
    return t

@st.cache_data
def load_future_data():
    if os.path.exists(FUTURE_CSV):
        df_f = pd.read_csv(FUTURE_CSV, dtype={'race_id': str, '枠番': str, '馬番': str}, encoding='utf-8-sig')
        df_f['race_id'] = df_f['race_id'].astype(str).str.zfill(12)
        df_f['place_name'] = df_f['race_id'].str[4:6].map({
            "01":"札幌","02":"函館","03":"福島","04":"新潟","05":"東京",
            "06":"中山","07":"中京","08":"京都","09":"阪神","10":"小倉"
        }).fillna("開催場")
        df_f['r_num'] = pd.to_numeric(df_f['race_id'].str[-2:], errors='coerce').fillna(1).astype(int)
        df_f['day_label'] = df_f['date'].astype(str).str.strip() if 'date' in df_f.columns else "当日"
        df_f['馬名_clean'] = df_f['馬名'].astype(str).apply(clean_name)
        if '推測脚質' in df_f.columns:
            df_f['推測脚質'] = df_f['推測脚質'].apply(normalize_kyakushitsu)
        else:
            df_f['推測脚質'] = "不明"
        for i, row in df_f.iterrows():
            if pd.isna(row['馬番']) or str(row['馬番']).strip() in ["", "nan", "NaN"]:
                df_f.at[i, '馬番'] = str(90 + i)
        return df_f
    return pd.DataFrame()

@st.cache_data
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            return joblib.load(CACHE_FILE)
        except Exception:
            return {}
    return {}

df_future = load_future_data()

# ==========================================
# 💎 シグナル抽出（前走6着以下×時計上位・条件替わり・着順乖離 統合）
# ==========================================
def enrich_unused_anauma_signals(df_race, cache_data, race_cat, is_graded):
    df = df_race.copy()
    horse_dict = cache_data.get('horse_dict', {})
    js_place_map = {f"{k[0]}_{k[1]}": v for k, v in cache_data.get('js_place_map', {}).items()}
    jp_place_map = {f"{k[0]}_{k[1]}": v for k, v in cache_data.get('jp_place_map', {}).items()}
    jd_place_map = {f"{k[0]}_{k[1]}": v for k, v in cache_data.get('jd_place_map', {}).items()}
    jt_place_map = {f"{k[0]}_{k[1]}": v for k, v in cache_data.get('jt_place_map', {}).items()}

    df['騎手_clean'] = df['騎手'].astype(str).apply(clean_name) if '騎手' in df.columns else ""
    df['調教師_clean'] = (
        df['調教師'].astype(str).str.replace(r'\[.*?\]\\n', '', regex=True).apply(clean_name)
        if '調教師' in df.columns else ""
    )
    surf = str(df['surface'].iloc[0]).strip() if 'surface' in df.columns and len(df) > 0 else "不明"
    place_nm = str(df['place_name'].iloc[0]).strip() if 'place_name' in df.columns and len(df) > 0 else "不明"
    dist_val = float(pd.to_numeric(df['distance'].iloc[0], errors='coerce') or 1600.0) if 'distance' in df.columns and len(df) > 0 else 1600.0
    dist_cat = "短距離" if dist_val <= 1300 else ("マイル" if dist_val <= 1700 else ("中距離" if dist_val <= 2100 else "長距離"))

    df['u_ema5_ti'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema5_タイム指数', np.nan))
    df['u_ema10_ti'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema10_タイム指数', np.nan))
    df['u_ema20_ti'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema20_タイム指数', np.nan))
    df['u_prev1_ti'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_タイム指数', np.nan))
    df['u_ema3_pz'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema3_prize', 0.0)).fillna(0.0)
    df['u_ema10_pz'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema10_prize', 0.0)).fillna(0.0)
    df['u_ema20_pz'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('ema20_prize', 0.0)).fillna(0.0)
    df['u_prev1_rk'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_rank_num', np.nan))
    df['u_horse_pr'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('horse_place_rate', 0.0)).fillna(0.0)
    df['u_baba_same'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_同条件_馬場指数', np.nan))
    df['u_prev1_dist'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_距離', np.nan))
    df['u_prev1_surf'] = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_芝ダ', ''))

    if '前走着順' in df.columns:
        order_num = pd.to_numeric(df['前走着順'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
        df['u_prev1_rk'] = order_num.fillna(df['u_prev1_rk'])

    if '前走上がり3F' in df.columns:
        agari_s = pd.to_numeric(df['前走上がり3F'], errors='coerce')
    else:
        agari_s = pd.Series(np.nan, index=df.index)
    agari_cache = df['馬名_clean'].map(lambda h: horse_dict.get(h, {}).get('prev1_上り', np.nan))
    df['u_prev1_agari'] = agari_s.fillna(agari_cache)

    df['u_js_pr'] = (df['騎手_clean'] + "_" + surf).map(js_place_map).fillna(0.15)
    df['u_jp_pr'] = (df['騎手_clean'] + "_" + place_nm).map(jp_place_map).fillna(0.15)
    df['u_jd_pr'] = (df['騎手_clean'] + "_" + dist_cat).map(jd_place_map).fillna(0.15)
    df['u_jt_pr'] = (df['騎手_clean'] + "_" + df['調教師_clean']).map(jt_place_map).fillna(0.15)

    def calc_z(series):
        s = pd.to_numeric(series, errors='coerce')
        if s.notna().sum() < 3:
            return pd.Series(0.0, index=series.index)
        mean_v, std_v = s.mean(), s.std()
        if pd.isna(std_v) or std_v < 1e-6:
            return pd.Series(0.0, index=series.index)
        return ((s - mean_v) / std_v).fillna(0.0)

    def calc_ratio(series):
        s = pd.to_numeric(series, errors='coerce').fillna(0.0)
        mx = s.max()
        if pd.isna(mx) or mx <= 1e-6:
            return pd.Series(0.0, index=series.index)
        return (s / mx).fillna(0.0)

    df['z_ema5_ti'] = calc_z(df['u_ema5_ti'])
    df['z_ema10_ti'] = calc_z(df['u_ema10_ti'])
    df['z_prev1_ti'] = calc_z(df['u_prev1_ti'])
    df['rk_ema20_ti'] = pd.to_numeric(df['u_ema20_ti'], errors='coerce').rank(ascending=False, method='min', na_option='bottom')
    df['rk_prev1_ti'] = pd.to_numeric(df['u_prev1_ti'], errors='coerce').rank(ascending=False, method='min', na_option='bottom')
    df['rk_prev1_agari'] = pd.to_numeric(df['u_prev1_agari'], errors='coerce').rank(ascending=True, method='min', na_option='bottom')

    df['rt_ema3_pz'] = calc_ratio(df['u_ema3_pz'])
    df['rt_ema20_pz'] = calc_ratio(df['u_ema20_pz'])
    df['diff_ema10_pz'] = df['u_ema10_pz'] - df['u_ema10_pz'].mean()

    df['rt_horse_pr'] = calc_ratio(df['u_horse_pr'])
    df['z_horse_pr'] = calc_z(df['u_horse_pr'])
    df['z_baba'] = calc_z(df['u_baba_same'])
    df['z_js_pr'] = calc_z(df['u_js_pr'])
    df['z_jp_pr'] = calc_z(df['u_jp_pr'])
    df['rk_jd_pr'] = pd.to_numeric(df['u_jd_pr'], errors='coerce').rank(ascending=False, method='min', na_option='bottom')
    df['z_jd_pr'] = calc_z(df['u_jd_pr'])
    df['z_jt_pr'] = calc_z(df['u_jt_pr'])

    tags_all, prompt_sig_all, stat_bonus_scores = [], [], []

    for _, r in df.iterrows():
        badges, p_texts = [], []
        s_score = 0.0

        z_e5 = float(r['z_ema5_ti'])
        z_e10 = float(r['z_ema10_ti'])
        z_p1 = float(r['z_prev1_ti'])
        max_ti_z = max(z_e5, z_e10, z_p1)
        rk_e20 = int(r['rk_ema20_ti']) if pd.notna(r['rk_ema20_ti']) else 99
        rk_p1_ti = int(r['rk_prev1_ti']) if pd.notna(r['rk_prev1_ti']) else 99
        rk_ag = int(r['rk_prev1_agari']) if pd.notna(r['rk_prev1_agari']) else 99
        rt_pz3 = float(r['rt_ema3_pz'])
        rt_pz20 = float(r['rt_ema20_pz'])
        diff_pz10 = float(r['diff_ema10_pz'])
        p1_rk = int(r['u_prev1_rk']) if pd.notna(r['u_prev1_rk']) else 99
        rt_hpr = float(r['rt_horse_pr'])
        z_hpr = float(r['z_horse_pr'])
        z_js = float(r['z_js_pr'])
        z_jp = float(r['z_jp_pr'])
        rk_jd = int(r['rk_jd_pr']) if pd.notna(r['rk_jd_pr']) else 99
        z_jd = float(r['z_jd_pr'])
        z_jt = float(r['z_jt_pr'])
        z_bb = float(r['z_baba'])

        # 1. 隠れ時計上位
        clock_hit = (z_e5 >= 0.55 or z_e10 >= 0.55 or rk_p1_ti <= 3 or (race_cat == "2歳戦" and rk_e20 <= 4))
        if clock_hit:
            badges.append(f"💎隠れ時計上位(前走{rk_p1_ti}位/指数Z{max(z_e5, z_e10):+.1f})")
            p_texts.append(f"💎【隠れ時計上位】タイム指数Z:{max(z_e5, z_e10):+.2f} / 前走指数:{rk_p1_ti}位 / 長期指数:{rk_e20}位")
            s_score += 2.0 if (z_e5 >= 0.8 or z_e10 >= 0.8 or rk_p1_ti <= 2) else 1.4

        # 2. 前走6着以下×タイム指数上位（巻き返し穴馬）
        if p1_rk >= 6 and (z_e5 >= 0.45 or rk_p1_ti <= 4):
            rebound_add = 0.8 if clock_hit else 1.2
            badges.append(f"💎前走{p1_rk}着も時計上位(巻き返し)")
            p_texts.append(f"💎【前走大敗×隠れ時計上位】前走{p1_rk}着敗退もタイム指数Z:{z_e5:+.2f}/前走指数{rk_p1_ti}位で巻き返し圏")
            s_score += rebound_add
        elif p1_rk >= 6 and max_ti_z >= 0.30:
            badges.append(f"💎着順乖離({p1_rk}着/指数Z{max_ti_z:+.1f})")
            p_texts.append(f"💎【着順乖離・隠れ好走】前走{p1_rk}着も指数Z:{max_ti_z:+.2f}で着順以上に走る力あり")
            s_score += 1.4

        # 3. 条件替わりショック（距離短縮・延長・芝ダ替わり × 適性）
        prev_d = pd.to_numeric(r.get('u_prev1_dist'), errors='coerce')
        prev_s = str(r.get('u_prev1_surf', '')).strip()
        dist_changed = pd.notna(prev_d) and abs(float(prev_d) - dist_val) >= 100.0
        surf_changed = bool(prev_s and prev_s != surf)
        if (dist_changed or surf_changed) and (z_jd >= 0.45 or z_js >= 0.60 or rt_hpr >= 0.65):
            chg_desc = []
            if dist_changed:
                chg_desc.append(f"{int(prev_d)}m→{int(dist_val)}m")
            if surf_changed:
                chg_desc.append(f"{prev_s}→{surf}")
            badges.append(f"💎条件替わり({'/'.join(chg_desc)}/距Z{z_jd:+.1f})")
            p_texts.append(f"💎【条件替わりショック】{'・'.join(chg_desc)}替わり / 距離区分複勝Z:{z_jd:+.2f} / 複勝率比:{rt_hpr:.2f}")
            s_score += 2.0

        # 4. 隠れ格上・賞金上位
        if (is_graded and (rt_pz3 >= 0.47 or diff_pz10 >= 80.0)) or (not is_graded and race_cat != "2歳戦" and rt_pz20 >= 0.57):
            pz_label = f"近3走賞金比{rt_pz3:.2f}" if is_graded else f"長期賞金比{rt_pz20:.2f}"
            badges.append(f"💎隠れ格上({pz_label})")
            p_texts.append(f"💎【隠れ格上・賞金上位】{pz_label}（高レベル戦実績）")
            s_score += 1.9 if is_graded else 1.4

        # 5. 舞台職人騎手
        if z_js >= 1.15 or (is_graded and z_jp >= 0.65):
            badges.append(f"💎舞台職人騎手(芝ダZ{z_js:+.1f}/場Z{z_jp:+.1f})")
            p_texts.append(f"💎【舞台職人騎手】芝ダ複勝Z:{z_js:+.2f} / 当開催場複勝Z:{z_jp:+.2f} / 距離順位:{rk_jd}位")
            s_score += 1.9 if is_graded else 1.3

        # 6. 時計×末脚コンボ
        if rk_p1_ti <= 5 and rk_ag <= 3:
            badges.append(f"💎指数{rk_p1_ti}位×上り{rk_ag}位")
            p_texts.append(f"💎【時計×末脚コンボ】前走指数{rk_p1_ti}位×上がり{rk_ag}位")
            s_score += 1.7 if race_cat == "2歳戦" else 1.2

        # 7. 前走善戦×安定複勝
        if p1_rk <= 5 and (rt_hpr >= 0.58 or z_hpr >= 0.35):
            badges.append(f"💎前走{p1_rk}着×複勝安定")
            p_texts.append(f"💎【前走善戦×安定複勝】前走{p1_rk}着 / 通算複勝率比:{rt_hpr:.2f}")
            s_score += 1.2

        # 8. 特注適性
        if z_jt >= 1.20 or z_bb >= 1.0:
            sub_b = []
            if z_jt >= 1.20:
                sub_b.append(f"コンビZ{z_jt:+.1f}")
            if z_bb >= 1.0:
                sub_b.append(f"馬場Z{z_bb:+.1f}")
            badges.append(f"💎{'・'.join(sub_b)}")
            p_texts.append(f"💎【特注適性】{' / '.join(sub_b)}")
            s_score += 1.3

        tags_all.append(" ".join([f"<span class='ana-trigger-badge'>{b}</span>" for b in badges]) if badges else "-")
        prompt_sig_all.append(" / ".join(p_texts) if p_texts else "特筆シグナルなし(標準)")
        stat_bonus_scores.append(round(s_score, 2))

    df['ana_badges_html'] = tags_all
    df['ana_prompt_signals'] = prompt_sig_all
    df['ana_stat_score'] = stat_bonus_scores
    return df

def render_race_predictions(race_id_target):
    if df_future.empty:
        return None, None
    cache_data = load_cache()
    if not cache_data:
        st.warning("⚠️ キャッシュファイル(app_cache.pkl)が見つかりません。")
        return None, None
    
    df = df_future[df_future['race_id'].astype(str) == str(race_id_target)].copy()
    if df.empty:
        return None, None

    all_preds = cache_data.get('predictions', {})
    target_key = str(race_id_target).zfill(12)
    predictions = all_preds.get(target_key) or all_preds.get(str(race_id_target))
    if not predictions:
        st.error(f"⚠️ レースID '{target_key}' の計算済みデータが見つかりません。")
        return None, None

    horse_preds = predictions.get('horses', {})
    df['win_prob'] = df['馬名_clean'].map(lambda x: float(horse_preds.get(x, {}).get('win_prob', 0.1)))
    df['quinella_prob'] = compute_quinella_probs(df['win_prob'].values)

    def fill_kyakushitsu(row):
        curr = row.get('推測脚質', '不明')
        if curr != '不明':
            return curr
        cp_k = horse_preds.get(row['馬名_clean'], {}).get('推測脚質', '')
        return normalize_kyakushitsu(cp_k)
    df['推測脚質'] = df.apply(fill_kyakushitsu, axis=1)

    r_name = str(df['race_name'].iloc[0]) if 'race_name' in df.columns else ""
    race_cat, _, _, _, is_graded = detect_race_category(r_name, df)
    df = enrich_unused_anauma_signals(df, cache_data, race_cat, is_graded)

    df = df.sort_values(by=['win_prob'], ascending=False).reset_index(drop=True)
    mark_list = ['◎', '◯', '▲', '△', '注']
    df['初期印'] = [mark_list[i] if i < len(mark_list) else '消' for i in range(len(df))]

    try:
        race_day = int(target_key[8:10])
    except Exception:
        race_day = 1

    return df, race_day

# ==========================================
# 🎯 加算方式＋穴シグナル強化「注」選出ロジック
# ==========================================
def select_chuu_horse(outsiders_df, race_cat, is_graded=False, race_name=""):
    if outsiders_df is None or outsiders_df.empty:
        return ""

    elig = outsiders_df.copy()
    elig['accel_pts'] = elig.apply(
        lambda r: get_training_accel_bonus(r.get('調教タイム'), race_name), axis=1
    )
    elig['chuu_total_eval'] = (
        (elig['win_prob'] * 100.0) * 0.45
        + (elig.get('ana_stat_score', 0.0) * 4.2)
        + (elig['accel_pts'] * 1.2)
        + ((elig['補正係数'] - 1.0) * 15.0)
    )
    elig = elig.sort_values(by=['chuu_total_eval', 'ana_stat_score', '補正係数'], ascending=[False, False, False])
    return str(elig.iloc[0]['馬名_clean'])

# ==========================================
# 💰 期待値・混戦度（ヒモ荒れ：ワイド・3連複）判定
# ==========================================
def evaluate_betting_strategy(horses_list):
    picked = {h['最終印']: h for h in horses_list if h.get('最終印') != '消'}
    h_hon = picked.get('◎')
    if not h_hon:
        return "標準", "ev-banner-b", "データ待機中", ""

    hon_pop = int(h_hon.get('人気', 99))
    hon_odds = float(h_hon.get('オッズ', 0.0))
    hon_q = float(h_hon.get('final_quinella_prob', h_hon.get('quinella_prob', 0.3))) * 100

    total_stat = sum(float(h.get('ana_stat_score', 0.0)) for h in horses_list)
    is_volatile = total_stat >= 16.0

    u_hon = h_hon.get('馬番', '-')
    u_tai = picked.get('◯', {}).get('馬番', '-')
    u_tan = picked.get('▲', {}).get('馬番', '-')
    u_ren = picked.get('△', {}).get('馬番', '-')
    u_chuu = picked.get('注', {}).get('馬番', '-')

    sanren_plan = ""
    col2 = [x for x in [u_tai, u_tan] if x and x not in ('-', '未定')]
    col3 = [x for x in [u_tai, u_tan, u_ren, u_chuu] if x and x not in ('-', '未定')]
    if u_hon not in ('-', '未定') and len(col2) >= 1 and len(col3) >= 2:
        wide_targets = [x for x in [u_chuu, u_tan] if x and x not in ('-', '未定')]
        wide_str = " / ".join([f"◎{u_hon}-{w}" for w in wide_targets]) if wide_targets else f"◎{u_hon}-穴"
        sanren_plan = (
            f"三連複フォーメーション（1列目: ◎{u_hon} / 2列目: {','.join(col2)} / "
            f"3列目: {','.join(col3)}）＋ ワイド（{wide_str}）"
        )

    if is_volatile:
        return (
            f"🌪️ 【混戦・ヒモ荒れ警戒レース】穴シグナル合計 {total_stat:.1f}pt / ◎({h_hon['馬名']}) 軸評価",
            "ev-banner-a",
            f"統計シグナルが複数点灯する波乱含みの構成です。馬連は中穴相手を中心に、<b>『ワイド（◎-注等）』</b>や<b>『3連複フォーメーション』</b>で注・△の3着突っ込みもケアする形が有効です。",
            sanren_plan
        )

    if hon_pop != 99 and hon_odds > 1.0 and ((3 <= hon_pop <= 8) or (hon_odds >= 5.0 and hon_pop <= 10)):
        return (
            f"🔥 【パターンA：中穴期待値レース】◎({h_hon['馬名']})が{hon_pop}番人気({hon_odds:.1f}倍)",
            "ev-banner-a",
            f"最終◎({h_hon['馬名']})と▲△注の穴・統計シグナル馬を組み合わせた中穴馬連を狙いやすいレースです。安い目ばかりならオッズを見て取捨してください。",
            sanren_plan
        )

    return (
        f"🎯 【パターンB：◎◯軸 × ▲△注穴ブースト】◎({h_hon['馬名']}・連対率{hon_q:.0f}%)",
        "ev-banner-b",
        f"◎◯の軸バランスを維持しつつ、▲△注に加算ブースト（0.50 / 1.50 / 0.015）で拾った穴・巻き返し馬を配置しています。オッズを見て中穴〜高配当ゾーンを中心に検討してください。",
        sanren_plan
    )

# ==========================================
# 🧠 コア計算＆Gemini実行関数（上限1.50 × ▲△注加算方式）
# ==========================================
def run_gemini_for_race(t_id, max_retries=4):
    t_rows = df_future[df_future['race_id'].astype(str) == str(t_id)]
    if t_rows.empty:
        return None
    r_info = t_rows.iloc[0]
    display_race_name = r_info.get('race_name', '')
    if pd.isna(display_race_name) or display_race_name == 'nan':
        display_race_name = ''
    surface_info = r_info.get('surface', '不明')
    distance_info = r_info.get('distance', '')

    if is_excluded_race(display_race_name, surface_info):
        return None

    res_df, race_day = render_race_predictions(t_id)
    if res_df is None:
        return None

    race_cat, mode_label, addon_prompt, _, is_graded = detect_race_category(display_race_name, res_df)
    active_system_instruction = base_system_instruction + "\n" + addon_prompt

    total_horses = len(res_df)
    weights = pd.to_numeric(res_df['斤量'], errors='coerce').fillna(55.0)
    min_w, max_w = float(weights.min()), float(weights.max())
    has_weight_gap = (max_w - min_w) >= 0.5

    res_df['chokyo_summary'] = [
        parse_training_lap_stats(r.get('調教タイム'), display_race_name, r.get('調教評価'))
        for _, r in res_df.iterrows()
    ]
    res_df['accel_pts'] = [
        get_training_accel_bonus(r.get('調教タイム'), display_race_name)
        for _, r in res_df.iterrows()
    ]
    res_df['weight_info'] = [
        format_weight_analysis(
            float(r.get('斤量', 55.0)) if pd.notna(r.get('斤量')) else 55.0,
            min_w, max_w, has_weight_gap, r.get('前走斤量'), r.get('前走着順', '')
        )
        for _, r in res_df.iterrows()
    ]

    kyaku_counts = res_df['推測脚質'].value_counts().to_dict()
    nige_cnt = kyaku_counts.get('逃げ', 0)
    senko_cnt = kyaku_counts.get('先行', 0)
    pace_hint = (
        "単騎逃げ濃厚（逃げ1頭）" if nige_cnt == 1 else
        (f"先行・逃げ多数（逃げ{nige_cnt}・先行{senko_cnt}）でハイペース流れやすい" if (nige_cnt + senko_cnt) >= 6 else "平均〜落ち着きやすい流れ")
    )

    table_summary = []
    for _, r in res_df.iterrows():
        display_waku = format_waku(r.get('枠番'))
        display_m = format_umaban(r.get('馬番'), placeholder="未定")
        win_val = float(r.get('win_prob', 0)) * 100
        q_val = float(r.get('quinella_prob', 0)) * 100
        past_summary = parse_past_race_stats(
            order_str=r.get('前走着順', '-'),
            passage_str=r.get('前走通過順', '-'),
            agari_str=r.get('前走上がり3F', '-'),
            agari_rank=r.get('前走上がり順位', None),
            past_tousuu=r.get('前走頭数', None),
            interval_str=r.get('間隔', '')
        )
        info = (
            f"枠:{display_waku} | 馬番:{display_m} | 馬名:{r.get('馬名','')} | "
            f"Python勝率:{win_val:.1f}%(連対率:{q_val:.1f}%) | "
            f"統計シグナル:[{r.get('ana_prompt_signals', '標準')}] | "
            f"{r['weight_info']} | 脚質:{r.get('推測脚質', '不明')} | "
            f"前走:{past_summary} | 調教:{r['chokyo_summary']}"
        )
        table_summary.append(info)

    prompt = f"""
以下の出走馬データに基づき、全出走馬（{total_horses}頭すべて）の補正係数（0.80〜1.50）と短評、およびレース全体のsummaryを出力してください。
※人気・オッズは非公開です。展開利（単騎逃げ・ハイペース等）と統計シグナルを積極的に評価してください。

【適用評価モード】: {mode_label}（区分:{race_cat}{' / 重賞・格上特別' if is_graded else ''}）
【対象レース】: {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 ({surface_info}{distance_info}m / 開催{race_day}日目)
【出走頭数】: {total_horses}頭 / 脚質構成参考: {pace_hint}
【斤量条件】: {"【全頭同斤量】" if not has_weight_gap else f"【斤量差あり】最軽量:{min_w:.1f}kg 〜 最重量:{max_w:.1f}kg"}

【出走馬データ一覧】
{chr(10).join(table_summary)}
"""

    client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})
    response = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=active_system_instruction,
                    temperature=0.15,
                    response_mime_type="application/json",
                    response_schema=RaceCoefficientResult,
                )
            )
            break
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(15 * (attempt + 1))
            else:
                raise e

    result = RaceCoefficientResult.model_validate_json(response.text)
    coeff_df = pd.DataFrame([c.model_dump() for c in result.coefficients])
    coeff_df['馬名_clean'] = coeff_df['馬名'].astype(str).apply(clean_name)
    coeff_df_clean = (
        coeff_df[['馬名_clean', '補正係数', '短評']]
        .dropna(subset=['馬名_clean'])
        .drop_duplicates(subset=['馬名_clean'], keep='first')
    )
    
    merged = pd.merge(res_df, coeff_df_clean, on='馬名_clean', how='left')
    merged['補正係数'] = merged['補正係数'].fillna(1.0)
    merged['短評'] = merged['短評'].fillna('データ保留')
    
    min_cap = 0.85 if is_graded else 0.80
    max_cap = 1.50
    merged['補正係数'] = merged['補正係数'].astype(float).clip(lower=min_cap, upper=max_cap)
    merged['オッズ'] = pd.to_numeric(merged.get('オッズ', 0.0), errors='coerce').fillna(0.0)
    
    # 1) 万馬券特化軸スコア：基礎勝率×補正係数に穴/巻き返しシグナルを加味
    merged['upside_boost'] = (
        np.clip(merged.get('ana_stat_score', 0.0).astype(float), 0.0, 8.0) * 0.018
        + np.maximum(0.0, merged['補正係数'].astype(float) - 1.15) * 0.12
    )
    merged['axis_score'] = (merged['win_prob'].astype(float) * merged['補正係数'].astype(float)) + merged['upside_boost']

    def _manbaken_axis_key(row):
        pop_v = float(row.get('人気', 99) or 99)
        st_v = float(row.get('ana_stat_score', 0.0) or 0.0)
        cf_v = float(row.get('補正係数', 1.0) or 1.0)
        chalk_penalty = -0.04 if (pop_v == 1.0 and st_v < 3.0 and cf_v < 1.25) else 0.0
        return float(row['axis_score']) + chalk_penalty

    merged['_mb_key'] = merged.apply(_manbaken_axis_key, axis=1)
    axis_ranked = merged.sort_values(by=['_mb_key', 'axis_score'], ascending=[False, False]).reset_index(drop=True)
    honmei_clean = axis_ranked.iloc[0]['馬名_clean'] if len(axis_ranked) > 0 else ""
    taikou_clean = axis_ranked.iloc[1]['馬名_clean'] if len(axis_ranked) > 1 else ""
    axis_cleans = {c for c in [honmei_clean, taikou_clean] if c}

    # 2) ▲・△・注 は加算方式（0.50 / 1.50 / 0.015）＋穴ブーストで穴馬が滑り込みやすくする
    rem_df = merged[~merged['馬名_clean'].isin(axis_cleans)].copy()
    p3_score_map = {}
    if not rem_df.empty:
        p3_scores, p3_bonuses = [], []
        for _, r in rem_df.iterrows():
            base_p = float(r['win_prob'])
            mult = float(r['補正係数'])
            stat_sc = float(r.get('ana_stat_score', 0.0))
            accel_pt = float(r.get('accel_pts', 0.0))

            capped_b = min(0.065, 0.014 * stat_sc + (0.015 if (stat_sc >= 1.8 and mult >= 1.10) else 0.0))
            ana_boost = (capped_b * 1.50) + (stat_sc * 0.015) + (accel_pt * 0.008)
            p3_val = (base_p * mult * 0.50) + ana_boost
            p3_scores.append(p3_val)
            p3_bonuses.append(round(ana_boost * 100, 1))

        rem_df['p3_score'] = p3_scores
        rem_df['bonus_pct'] = p3_bonuses
        rem_df = rem_df.sort_values(by=['p3_score', 'ana_stat_score', '補正係数'], ascending=[False, False, False]).reset_index(drop=True)

        tana_clean = rem_df.iloc[0]['馬名_clean'] if len(rem_df) > 0 else ""
        renka_clean = rem_df.iloc[1]['馬名_clean'] if len(rem_df) > 1 else ""
        outsiders_for_chuu = rem_df.iloc[2:].copy() if len(rem_df) > 2 else pd.DataFrame()
        chuu_clean = select_chuu_horse(
            outsiders_for_chuu, race_cat=race_cat, is_graded=is_graded, race_name=display_race_name
        )

        bonus_map = dict(zip(rem_df['馬名_clean'], rem_df['bonus_pct']))
        p3_score_map = dict(zip(rem_df['馬名_clean'], rem_df['p3_score']))
        merged['bonus_pct'] = merged['馬名_clean'].map(lambda c: bonus_map.get(c, 0.0))
    else:
        tana_clean, renka_clean, chuu_clean = "", "", ""
        merged['bonus_pct'] = 0.0

    # 表示用の補正後勝率・連対率は、印の序列（◎>◯>▲>△>注>消）と矛盾しない評価重みで算出
    disp_weights = []
    for _, r in merged.iterrows():
        c_name = r['馬名_clean']
        if c_name == honmei_clean:
            w_d = max(float(r['axis_score']) * 1.15, 0.14)
        elif c_name == taikou_clean:
            w_d = max(float(r['axis_score']) * 1.05, 0.12)
        elif c_name == tana_clean:
            w_d = max(p3_score_map.get(c_name, 0.08) * 1.10, 0.10)
        elif c_name == renka_clean:
            w_d = max(p3_score_map.get(c_name, 0.06) * 0.95, 0.085)
        elif c_name == chuu_clean:
            w_d = max(p3_score_map.get(c_name, 0.05) * 0.85, 0.07)
        else:
            w_d = min(float(r['win_prob']) * float(r['補正係数']) * 0.35, 0.06)
        disp_weights.append(max(0.005, w_d))

    w_arr = np.array(disp_weights, dtype=float)
    merged['final_prob'] = w_arr / w_arr.sum() if w_arr.sum() > 0 else merged['win_prob']
    merged['final_quinella_prob'] = compute_quinella_probs(merged['final_prob'].values)
    merged['軸信頼度'] = [
        calc_axis_confidence(fp, fq, c, s)
        for fp, fq, c, s in zip(
            merged['final_prob'],
            merged['final_quinella_prob'],
            merged['補正係数'],
            merged.get('ana_stat_score', pd.Series([0.0] * len(merged)))
        )
    ]

    def assign_mark(m_clean):
        if m_clean == honmei_clean:
            return '◎'
        elif m_clean == taikou_clean:
            return '◯'
        elif tana_clean and m_clean == tana_clean:
            return '▲'
        elif renka_clean and m_clean == renka_clean:
            return '△'
        elif chuu_clean and m_clean == chuu_clean:
            return '注'
        return '消'
    
    merged['最終印'] = merged['馬名_clean'].apply(assign_mark)
    merged['短評'] = merged.apply(lambda r: sanitize_comment_by_mark(r.get('短評', ''), r.get('最終印', '消')), axis=1)
    
    mark_order = {'◎': 0, '◯': 1, '▲': 2, '△': 3, '注': 4, '消': 5}
    merged['mark_rank'] = merged['最終印'].map(mark_order)
    merged = merged.sort_values(by=['mark_rank', 'final_prob'], ascending=[True, False]).drop(columns=['mark_rank']).reset_index(drop=True)

    clean_summary = sanitize_comment_by_mark(result.summary, '◯')
    r_row = merged[merged['最終印'] == '◎']
    o_row = merged[merged['最終印'] == '◯']
    chuu_row = merged[merged['最終印'] == '注']
    sync_notes = []
    if not r_row.empty:
        sync_notes.append(f"本命(◎)は{r_row.iloc[0]['馬名']}（×{r_row.iloc[0]['補正係数']:.2f}）")
    if not o_row.empty:
        sync_notes.append(f"対抗(◯)は{o_row.iloc[0]['馬名']}（×{o_row.iloc[0]['補正係数']:.2f}）")
    if not chuu_row.empty:
        sync_notes.append(f"特注(注)は{chuu_row.iloc[0]['馬名']}（×{chuu_row.iloc[0]['補正係数']:.2f}）")
    final_summary = f"{clean_summary} 【結論：{' / '.join(sync_notes)}】" if sync_notes else clean_summary

    def get_horse_info_by_mark(mk):
        sub = merged[merged['最終印'] == mk]
        if sub.empty:
            return None
        row_h = sub.iloc[0]
        u_fmt = format_umaban(row_h.get('馬番'), placeholder="-")
        ninki = int(float(row_h['人気'])) if pd.notna(row_h.get('人気')) else 99
        odds = float(row_h['オッズ']) if pd.notna(row_h.get('オッズ')) else 99.9
        return {
            'mark': mk, 'umaban': u_fmt, 'name': row_h['馬名'],
            'ninki': ninki, 'odds': odds,
            'coeff': float(row_h.get('補正係数', 1.0)),
            'tanpyo': row_h.get('短評', '-')
        }

    h1, h2, h3, h4, h_chuu = [get_horse_info_by_mark(m) for m in ['◎', '◯', '▲', '△', '注']]
    filtered_pairs_data = []
    axis_horses = [h for h in [h1, h2] if h is not None]
    target_horses = [h for h in [h1, h2, h3, h4, h_chuu] if h is not None]

    seen_pairs = set()
    for ax in axis_horses:
        for tg in target_horses:
            if ax['umaban'] == tg['umaban'] or ax['umaban'] == "-" or tg['umaban'] == "-":
                continue
            pair_key = tuple(sorted([ax['umaban'], tg['umaban']]))
            if pair_key in seen_pairs:
                continue
            p_a = int(ax.get('ninki', 99))
            p_b = int(tg.get('ninki', 99))
            if p_a <= 3 and p_b <= 3 and (p_a + p_b) <= 4:
                continue
            seen_pairs.add(pair_key)
            filtered_pairs_data.append({
                "a_mark": ax['mark'], "a_umaban": ax['umaban'], "a_name": ax['name'], "a_ninki": ax['ninki'],
                "b_mark": tg['mark'], "b_umaban": tg['umaban'], "b_name": tg['name'], "b_ninki": tg['ninki']
            })

    horses_records = []
    for _, r in merged.iterrows():
        u_fmt = format_umaban(r.get('馬番'), placeholder="未定")
        horses_records.append({
            "初期印": r.get('初期印', '消'),
            "枠番": format_waku(r.get('枠番')),
            "馬番": u_fmt,
            "馬名": r.get('馬名', '-'),
            "推測脚質": str(r.get('推測脚質', '不明')),
            "人気": int(float(r['人気'])) if pd.notna(r.get('人気')) else 99,
            "オッズ": float(r['オッズ']) if pd.notna(r.get('オッズ')) else 99.9,
            "win_prob": float(r.get('win_prob', 0)),
            "quinella_prob": float(r.get('quinella_prob', 0)),
            "ana_badges_html": str(r.get('ana_badges_html', '-')),
            "ana_prompt_signals": str(r.get('ana_prompt_signals', '')),
            "ana_stat_score": float(r.get('ana_stat_score', 0.0)),
            "補正係数": float(r.get('補正係数', 1.0)),
            "bonus_pct": float(r.get('bonus_pct', 0.0)),
            "final_prob": float(r.get('final_prob', 0)),
            "final_quinella_prob": float(r.get('final_quinella_prob', 0)),
            "軸信頼度": int(r.get('軸信頼度', calc_axis_confidence(r.get('final_prob', 0), r.get('final_quinella_prob', 0), r.get('補正係数', 1.0), r.get('ana_stat_score', 0.0)))),
            "最終印": r.get('最終印', '消'),
            "短評": r.get('短評', '-')
        })

    payload = {
        "race_id": str(t_id),
        "date": str(r_info['day_label']),
        "place": str(r_info['place_name']),
        "r_num": int(r_info['r_num']),
        "race_name": str(display_race_name),
        "surface": str(surface_info),
        "distance": str(distance_info),
        "race_category": race_cat,
        "mode_label": mode_label,
        "is_shinba": False,
        "summary": final_summary,
        "bet_status": "BUY",
        "bet_reason": "",
        "filtered_pairs": filtered_pairs_data,
        "cut_pairs_str": [],
        "horses": horses_records
    }
    save_race_result(t_id, payload)
    return payload

def run_batch_races(target_rids, sel_date, day_df, txt_filename, overwrite=False):
    if not GEMINI_API_KEY:
        st.error("【設定エラー】GEMINI_API_KEYが設定されていません。")
        return
    if not target_rids:
        st.info("対象となるレースがありません。")
        return

    prog = st.progress(0)
    status_txt = st.empty()
    mode_word = "上書き再生成" if overwrite else "一括生成"

    for idx, (pl, rn, rnm, rid) in enumerate(target_rids):
        status_txt.info(f"⏳ ({idx+1}/{len(target_rids)}) {pl}{rn}R 【{rnm}】 を{mode_word}中...（4秒間隔）")
        try:
            run_gemini_for_race(rid)
        except Exception as e:
            st.error(f"❌ {pl}{rn}R エラー: {e}")
        prog.progress((idx + 1) / len(target_rids))
        if idx < len(target_rids) - 1:
            time.sleep(4.0)

    saved_after = load_saved_results()
    export_txt = build_daily_export_text(sel_date, day_df, saved_after)
    with open(txt_filename, "w", encoding="utf-8") as f:
        f.write(export_txt)

    status_txt.success(f"✅ 【{sel_date}】{len(target_rids)}レースの{mode_word}が完了しました！（保存先: {txt_filename}）")
    time.sleep(1.0)
    st.rerun()

def ensure_payload_fields(payload):
    horses = payload.get('horses', [])
    if not horses:
        return payload
    if any('quinella_prob' not in h for h in horses):
        q_arr = compute_quinella_probs([float(h.get('win_prob', 0.1)) for h in horses])
        for idx, h in enumerate(horses):
            h['quinella_prob'] = float(q_arr[idx])
    if any('final_quinella_prob' not in h for h in horses):
        fq_arr = compute_quinella_probs([float(h.get('final_prob', 0.1)) for h in horses])
        for idx, h in enumerate(horses):
            h['final_quinella_prob'] = float(fq_arr[idx])
    for h in horses:
        if '軸信頼度' not in h:
            h['軸信頼度'] = calc_axis_confidence(
                h.get('final_prob', 0.0),
                h.get('final_quinella_prob', 0.0),
                h.get('補正係数', 1.0),
                h.get('ana_stat_score', 0.0)
            )
    for h in horses:
        h.setdefault('推測脚質', '不明')
        h.setdefault('ana_badges_html', '-')
    return payload

def build_pairs_from_payload(payload):
    pairs = payload.get('filtered_pairs', [])
    if pairs:
        return pairs
    picked = {h['最終印']: h for h in payload.get('horses', []) if h.get('最終印') != '消'}
    axes = [picked[k] for k in ['◎', '◯'] if k in picked]
    targets = [picked[k] for k in ['◎', '◯', '▲', '△', '注'] if k in picked]
    out, seen = [], set()
    for ax in axes:
        for tg in targets:
            if ax['馬番'] == tg['馬番'] or ax['馬番'] in ("-", "未定") or tg['馬番'] in ("-", "未定"):
                continue
            key = tuple(sorted([ax['馬番'], tg['馬番']]))
            if key not in seen:
                seen.add(key)
                out.append({
                    "a_mark": ax['最終印'], "a_umaban": ax['馬番'], "a_name": ax['馬名'], "a_ninki": ax.get('人気', 99),
                    "b_mark": tg['最終印'], "b_umaban": tg['馬番'], "b_name": tg['馬名'], "b_ninki": tg.get('人気', 99)
                })
    return out

# ==========================================
# 📝 一括出力テキスト生成関数
# ==========================================
def build_daily_export_text(day_label, day_df, saved_all=None):
    if saved_all is None:
        saved_all = load_saved_results()
    lines = [f"【{day_label} 勝ちぱかくん AI予想 確定データ一覧（◎◯軸維持 × ▲△注中穴・波乱強化）】", "=" * 55, ""]
    
    for place in day_df['place_name'].unique():
        place_df = day_df[day_df['place_name'] == place]
        lines.append(f"■■■ {place}競馬場 ■■■")
        for r_num in sorted(place_df['r_num'].unique()):
            r_sub = place_df[place_df['r_num'] == r_num]
            r_id = str(r_sub['race_id'].iloc[0])
            r_name = str(r_sub['race_name'].iloc[0]).strip()
            surf = str(r_sub['surface'].iloc[0]).strip()
            dist = str(r_sub['distance'].iloc[0]).strip()
            if is_excluded_race(r_name, surf):
                continue
                
            lines.append(f"\n【{place}{r_num}R】{r_name}（{surf}{dist}m）")
            if r_id not in saved_all:
                lines.append("  ※未生成（一括生成ボタンを押してください）")
                continue
                
            res = ensure_payload_fields(saved_all[r_id])
            ev_title, _, _, sanren_plan = evaluate_betting_strategy(res['horses'])
            lines.append(f"  判定: {ev_title}")
            pairs = build_pairs_from_payload(res)
            if pairs:
                pair_txts = [f"{p['a_mark']}{p['a_umaban']}-{p['b_mark']}{p['b_umaban']}({p['a_ninki']}×{p['b_ninki']}人気)" for p in pairs]
                lines.append(f"  参考買い目（馬連 {len(pairs)}点）: {', '.join(pair_txts)}")
            if sanren_plan:
                lines.append(f"  ヒモ荒れケア案: {sanren_plan}")
            
            picked = [h for h in res['horses'] if h['最終印'] != '消']
            for h in picked:
                ninki_s = f"{h['人気']}人気 {h['オッズ']:.1f}倍" if h.get('人気', 99) != 99 else "-"
                kyaku_s = h.get('推測脚質', '不明')
                fq_pct = h.get('final_quinella_prob', 0.0) * 100
                conf_pt = int(h.get('軸信頼度', 0))
                sig_s = h.get('ana_prompt_signals', '')
                sig_disp = f" | {sig_s}" if sig_s and "特筆シグナルなし" not in sig_s else ""
                lines.append(
                    f"  {h['最終印']} {h['馬番']} {h['馬名']} "
                    f"({ninki_s} | 脚質:{kyaku_s} | 軸信頼度:{conf_pt}点 | 元:{h['win_prob']*100:.1f}% -> 補正後:{h['final_prob']*100:.1f}%[連対:{fq_pct:.1f}%] | 係数:×{h['補正係数']:.2f}{sig_disp}) : {h['短評']}"
                )
            lines.append(f"  [総括] {res['summary']}")
        lines.append("")
    return "\n".join(lines)

# ==========================================
# 📊 アプリ内テーブル描画関数
# ==========================================
def generate_base_table(disp_df):
    html = "<div class='table-container'><table class='kachi-table'>"
    html += (
        "<tr><th>枠</th><th>馬番</th><th style='text-align:left;'>馬名</th>"
        "<th>脚質</th><th>人気</th><th>オッズ</th><th>斤量</th><th>騎手</th>"
        "<th style='text-align:left;'>全685列＋巻き返し/条件替わりシグナル</th>"
        "<th>Python勝率</th><th>Python連対率</th><th>初期順位</th></tr>"
    )
    for _, r in disp_df.iterrows():
        display_waku = format_waku(r.get('枠番'))
        display_umaban = format_umaban(r.get('馬番'), placeholder="未定")
        win_val = float(r.get('win_prob', 0)) * 100
        q_val = float(r.get('quinella_prob', 0)) * 100
        kinryo_val = float(r.get('斤量', 55.0)) if pd.notna(r.get('斤量')) else 55.0
        kyaku_disp = f"<span class='kyaku-badge'>{r.get('推測脚質', '不明')}</span>"
        mark = r.get('初期印', '消')
        ninki_disp = f"{int(float(r['人気']))}人気" if pd.notna(r.get('人気')) else "-"
        odds_disp = f"{float(r['オッズ']):.1f}倍" if pd.notna(r.get('オッズ')) else "-"
        sig_html = r.get('ana_badges_html', '-')
        mark_disp = f"<span class='badge-mark {get_badge_class(mark)}'>{mark}</span>"
        html += (
            f"<tr><td><b>{display_waku}</b></td><td><b>{display_umaban}</b></td>"
            f"<td style='text-align:left; font-weight:bold;'>{r.get('馬名', '-')}</td>"
            f"<td>{kyaku_disp}</td><td>{ninki_disp}</td><td>{odds_disp}</td>"
            f"<td>{kinryo_val:.1f}kg</td><td>{r.get('騎手', '-')}</td>"
            f"<td style='text-align:left; white-space:normal;'>{sig_html}</td>"
            f"<td><b>{win_val:.1f}%</b></td><td style='color:#2980b9; font-weight:bold;'>{q_val:.1f}%</td>"
            f"<td>{mark_disp}</td></tr>"
        )
    html += "</table></div>"
    return html

def generate_fusion_table_from_payload(payload):
    payload = ensure_payload_fields(payload)
    html = "<div class='table-container'><table class='kachi-table'>"
    html += (
        "<tr><th>初期</th><th>枠</th><th>馬番</th><th style='text-align:left;'>馬名</th>"
        "<th>脚質</th><th>人気 (オッズ)</th><th style='text-align:left;'>統計特注シグナル</th>"
        "<th>軸信頼度</th><th>元勝率 (連対)</th><th>補正倍率</th><th>補正後勝率 (連対率)</th><th>最終印</th>"
        "<th style='text-align:left; min-width: 340px;'>補正理由 (統計×展開×調教×前走根拠)</th></tr>"
    )
    for h in payload['horses']:
        f_mark = h['最終印']
        b_mark = h['初期印']
        waku_disp = h.get('枠番', '-')
        kyaku_disp = f"<span class='kyaku-badge'>{h.get('推測脚質', '不明')}</span>"
        w_base = h['win_prob'] * 100
        q_base = h.get('quinella_prob', 0.0) * 100
        w_final = h['final_prob'] * 100
        q_final = h.get('final_quinella_prob', 0.0) * 100
        conf_pt = int(h.get('軸信頼度', 0))
        conf_color = "#c0392b" if conf_pt >= 75 else ("#2980b9" if conf_pt >= 55 else "#7f8c8d")
        conf_html = f"<b style='color:{conf_color}; font-size:15px;'>{conf_pt}点</b>" 
        mult = h['補正係数']
        bonus = h.get('bonus_pct', 0.0)
        ninki_disp = f"{h['人気']}人気 ({h['オッズ']:.1f}倍)" if h.get('人気', 99) != 99 else "-"
        sig_html = h.get('ana_badges_html', '-')
        
        if mult >= 1.15:
            mult_str = f"<span class='multiplier-up'>×{mult:.2f} ⬆</span>"
        elif mult <= 0.94:
            mult_str = f"<span class='multiplier-down'>×{mult:.2f} ⬇</span>"
        else:
            mult_str = f"<span class='multiplier-flat'>×{mult:.2f}</span>"
        if bonus > 0 and f_mark in ['▲', '△', '注']:
            mult_str += f"<br><span style='font-size:11.5px; color:#d35400;'>(加算+{bonus:.1f}pt)</span>"

        html += (
            f"<tr>"
            f"<td><span class='badge-mark {get_badge_class(b_mark)}'>{b_mark}</span></td>"
            f"<td>{waku_disp}</td><td><b>{h['馬番']}</b></td>"
            f"<td style='text-align:left; font-weight:bold;'>{h['馬名']}</td>"
            f"<td>{kyaku_disp}</td><td>{ninki_disp}</td>"
            f"<td style='text-align:left; white-space:normal; max-width:230px;'>{sig_html}</td>"
            f"<td>{conf_html}</td>"
            f"<td>{w_base:.1f}% <span style='color:#7f8c8d; font-size:12.5px;'>({q_base:.0f}%)</span></td>"
            f"<td>{mult_str}</td>"
            f"<td><b style='color:#e74c3c; font-size:15.5px;'>{w_final:.1f}%</b> "
            f"<span style='color:#2980b9; font-weight:bold; font-size:13.5px;'>({q_final:.1f}%)</span></td>"
            f"<td><span class='badge-mark {get_badge_class(f_mark)}'>{f_mark}</span></td>"
            f"<td style='text-align:left; font-size:13.5px; white-space:normal; line-height:1.45; padding: 8px; color:#2c3e50;'>{h['短評']}</td>"
            f"</tr>"
        )
    html += "</table></div>"
    return html

def display_saved_payload(payload):
    payload = ensure_payload_fields(payload)
    ev_title, ev_cls, ev_desc, sanren_plan = evaluate_betting_strategy(payload['horses'])

    sanren_html = (
        f"<div style='margin-top:6px; font-size:13.5px; color:#8e44ad;'><b>📌 ヒモ荒れケア案：</b>{sanren_plan}</div>"
    ) if sanren_plan else ""

    st.markdown(f"""
    <div class='{ev_cls}'>
        <div style='font-size:1.12rem; font-weight:bold; color:#2c3e50; margin-bottom:4px;'>{ev_title}</div>
        <div style='font-size:14.5px; color:#34495e; line-height:1.55;'>{ev_desc}</div>
        {sanren_html}
    </div>
    <div class='gemini-view-card'>
        <div class='gemini-view-title'>📝 トラックマンGeminiのレース統括 ({payload.get('mode_label', '標準モード')})</div>
        <p class='gemini-view-text'>{payload['summary']}</p>
    </div>
    """, unsafe_allow_html=True)

    picked = {h['最終印']: h for h in payload['horses'] if h['最終印'] != '消'}
    h1, h2, h_chuu = picked.get('◎'), picked.get('◯'), picked.get('注')
    filtered_pairs = build_pairs_from_payload(payload)
    total_points = len(filtered_pairs)

    u1_conf = f"・軸信頼度{int(h1.get('軸信頼度', 0))}点[{get_confidence_rank_label(h1.get('軸信頼度', 0))}]" if h1 else ""
    u1_disp = f"◎{h1['馬番']}({h1['馬名']}{u1_conf})" if h1 else "-"
    u2_disp = f"◯{h2['馬番']}({h2['馬名']})" if h2 else "-"
    chuu_ninki_str = f" / {h_chuu['人気']}人気 {h_chuu['オッズ']:.1f}倍" if h_chuu and h_chuu.get('人気', 99) != 99 else ""
    chuu_alert = (
        f"<div style='font-size: 14px; color: #d35400; margin-top: 6px;'>"
        f"💎 <b>特注馬[注]</b>: <b>{h_chuu['馬名']}（注{h_chuu['馬番']}{chuu_ninki_str}）</b> — {h_chuu['短評']}"
        f"</div>"
    ) if h_chuu else ""

    if filtered_pairs:
        buy_lines = [
            f"・<b>{p['a_mark']}{p['a_umaban']} ({p['a_name']}) － {p['b_mark']}{p['b_umaban']} ({p['b_name']})</b> "
            f"<span style='font-size:13px; color:#7f8c8d;'>[{p['a_ninki']}人気×{p['b_ninki']}人気]</span>"
            for p in filtered_pairs
        ]
        pairs_html = "<br>".join(buy_lines)
        title_str = f"🎟 算出買い目ベース：馬連フォーメーション（全展開時 {total_points}点 ※オッズを見て中穴〜高配当ゾーン中心に取捨してください）"
    else:
        pairs_html = "<span style='color:#7f8c8d;'>枠順未確定のため馬番展開待ち（枠順確定後に再計算してください）</span>"
        title_str = "🎟 算出買い目：枠順確定待ち"

    st.markdown(f"""
    <div class='sense-card'>
        <div class='sense-title'>{title_str}</div>
        <div style='font-size: 15px; color: #2c3e50; line-height: 1.8;'>
            🎯 <b>上位評価軸</b>： <b>{u1_disp} [軸1], {u2_disp} [軸2]</b><br>
            <div style='margin: 8px 0; padding: 10px 14px; background-color: #f8f9fa; border-radius: 6px;'>
                {pairs_html}
            </div>
        </div>
        {chuu_alert}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"<div class='section-header'>🔥 2. 全685列統計 × Geminiハイブリッド再評価結果 ({payload.get('mode_label', '')})</div>", unsafe_allow_html=True)
    st.markdown(generate_fusion_table_from_payload(payload), unsafe_allow_html=True)

def clear_all_caches():
    st.cache_data.clear()

# ==========================================
# 🎯 画面表示メイン処理
# ==========================================
st.sidebar.button("🔄 画面リロード", on_click=clear_all_caches, use_container_width=True)
st.sidebar.caption(f"保存先: `{RESULTS_STORE_FILE}`")

col_logo, col_main = st.columns([1, 4])
if os.path.exists(LOGO_FILE):
    with col_logo:
        st.image(LOGO_FILE, use_container_width=True)

with col_main:
    st.markdown("<div class='section-header' style='margin-top: 0;'>🎯 レース選択 & 日別一括生成／上書き再生成（中穴・波乱強化版）</div>", unsafe_allow_html=True)
    if df_future.empty:
        st.warning("出馬表データがありません。")
        st.stop()

    dates = sorted(df_future['day_label'].unique())
    sel_date = st.radio("開催日", dates, horizontal=True, label_visibility="collapsed")
    day_df = df_future[df_future['day_label'] == sel_date]
    saved_all_current = load_saved_results()
    safe_date = re.sub(r'[\\/:*?"<>|()]', '_', sel_date)
    txt_filename = os.path.join(BASE_DIR, f"blog_export_{safe_date}.txt")

    all_day_target_rids = []
    for place in day_df['place_name'].unique():
        p_df = day_df[day_df['place_name'] == place]
        for r_num in sorted(p_df['r_num'].unique()):
            r_sub = p_df[p_df['r_num'] == r_num]
            r_name = str(r_sub['race_name'].iloc[0]).strip()
            surf = str(r_sub['surface'].iloc[0]).strip()
            rid = str(r_sub['race_id'].iloc[0])
            if not is_excluded_race(r_name, surf):
                all_day_target_rids.append((place, r_num, r_name, rid))

    unbuilt_rids = [item for item in all_day_target_rids if item[3] not in saved_all_current]

    col_batch1, col_batch2 = st.columns([2, 1])
    with col_batch1:
        if st.button(f"🚀 【{sel_date}】未生成レースを一括生成（残り{len(unbuilt_rids)}R）", type="primary", use_container_width=True):
            if not unbuilt_rids:
                st.success(f"✅ 【{sel_date}】対象全レースは既に生成済みです！")
            else:
                run_batch_races(unbuilt_rids, sel_date, day_df, txt_filename, overwrite=False)

    export_txt_now = build_daily_export_text(sel_date, day_df, saved_all_current)
    with col_batch2:
        st.download_button(
            label=f"📥 【{sel_date}】一括テキストDL",
            data=export_txt_now,
            file_name=f"blog_export_{safe_date}.txt",
            mime="text/plain",
            use_container_width=True
        )

    with st.expander(f"🔁 【{sel_date}】全対象レースを一括再生成して上書き保存（全{len(all_day_target_rids)}R）", expanded=False):
        st.caption("既に保存済みの予想データをすべて最新ロジックで再計算して上書きします（API利用・数分かかります）。")
        allow_overwrite_day = st.checkbox("上書き再生成を実行することを確認しました", key=f"chk_over_{safe_date}")
        if st.button(
            f"♻️ 【{sel_date}】全{len(all_day_target_rids)}レースを一括再生成＆上書き保存",
            disabled=not allow_overwrite_day,
            use_container_width=True,
            key=f"btn_over_day_{safe_date}"
        ):
            run_batch_races(all_day_target_rids, sel_date, day_df, txt_filename, overwrite=True)

    with st.expander(f"📋 【{sel_date}】一括出力テキスト確認", expanded=False):
        st.text_area("確定買い目・全印データ", value=export_txt_now, height=300, label_visibility="collapsed")

    places = day_df['place_name'].unique()
    place_tabs = st.tabs([f"📍 {p}" for p in places])
    for i, place in enumerate(places):
        with place_tabs[i]:
            place_df = day_df[day_df['place_name'] == place]
            valid_races = []
            for r in sorted(place_df['r_num'].unique()):
                r_df = place_df[place_df['r_num'] == r]
                r_name = str(r_df.get('race_name', pd.Series([''])).iloc[0]).strip()
                surf = str(r_df.get('surface', pd.Series([''])).iloc[0]).strip()
                if not is_excluded_race(r_name, surf):
                    valid_races.append((r, r_df, r_name, str(r_df['race_id'].iloc[0])))

            place_rids = [(place, rn, rnm, rid) for rn, _, rnm, rid in valid_races]
            if place_rids:
                with st.expander(f"🔁 {place}競馬場の全{len(place_rids)}レースを一括再生成（上書き）", expanded=False):
                    allow_pl = st.checkbox(f"{place}の全{len(place_rids)}レースを上書き再生成する", key=f"chk_pl_{safe_date}_{place}")
                    if st.button(
                        f"♻️ {place}競馬場 一括再生成＆上書き保存",
                        disabled=not allow_pl,
                        key=f"btn_over_pl_{safe_date}_{place}"
                    ):
                        run_batch_races(place_rids, sel_date, day_df, txt_filename, overwrite=True)

            for j in range(0, len(valid_races), 6):
                cols = st.columns(6)
                for k in range(6):
                    if j + k < len(valid_races):
                        r, r_df, r_name, r_id = valid_races[j + k]
                        done_mark = "✅ " if r_id in saved_all_current else ""
                        btn_txt = f"{done_mark}{r}R {r_name}" if r_name and r_name != 'nan' else f"{done_mark}{r}R"
                        if cols[k].button(btn_txt, key=f"btn_{r_id}", use_container_width=True):
                            st.session_state['selected_race_id'] = r_id

if st.session_state.get('selected_race_id'):
    t_id = str(st.session_state['selected_race_id'])
    t_rows = df_future[df_future['race_id'].astype(str) == t_id]
    if t_rows.empty:
        st.stop()

    r_info = t_rows.iloc[0]
    st.markdown("---")
    
    display_race_name = r_info.get('race_name', '')
    if pd.isna(display_race_name) or display_race_name == 'nan':
        display_race_name = ''
    surface_info = r_info.get('surface', '不明')
    distance_info = r_info.get('distance', '')

    if is_excluded_race(display_race_name, surface_info):
        st.info("※新馬戦および障害戦は予想対象外です。")
        st.stop()

    res_df, race_day = render_race_predictions(t_id)
    race_cat, mode_label, _, badge_cls, is_graded = detect_race_category(display_race_name, res_df)
    mode_badge_html = f"<span class='{badge_cls}'>💎 {mode_label} (◎◯維持 × ▲△注中穴強化)</span>"

    st.markdown(
        f"<h2>🚀 {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 "
        f"{mode_badge_html} <span style='font-size:18px; color:#7f8c8d;'>({surface_info}{distance_info}m / 開催{race_day}日目)</span></h2>",
        unsafe_allow_html=True
    )
    
    if res_df is not None:
        st.markdown("<div class='section-header'>📊 1. Python基礎スコア ＆ 統計シグナル一覧</div>", unsafe_allow_html=True)
        st.markdown(generate_base_table(res_df), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        if t_id in saved_all_current:
            display_saved_payload(saved_all_current[t_id])
            if st.button(f"🔄 このレースのみ再計算して上書き保存（{mode_label}）", key=f"regen_{t_id}"):
                with st.spinner("🧠 統計シグナル×Geminiで再計算中..."):
                    payload = run_gemini_for_race(t_id)
                    if payload:
                        saved_after = load_saved_results()
                        with open(txt_filename, "w", encoding="utf-8") as f:
                            f.write(build_daily_export_text(sel_date, day_df, saved_after))
                        st.rerun()
        else:
            btn_label = f"⚡ 全685列統計×Gemini ハイブリッド予想生成＆自動保存（{mode_label}）"
            if st.button(btn_label, type="primary", use_container_width=True):
                if not GEMINI_API_KEY:
                    st.error("【設定エラー】GEMINI_API_KEYが設定されていません。")
                    st.stop()
                with st.spinner(f"🧠 【{mode_label}】統計シグナルと展開・調教文脈を統合鑑定中..."):
                    payload = run_gemini_for_race(t_id)
                    if payload:
                        saved_after = load_saved_results()
                        with open(txt_filename, "w", encoding="utf-8") as f:
                            f.write(build_daily_export_text(sel_date, day_df, saved_after))
                        st.rerun()