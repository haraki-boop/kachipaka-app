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
st.set_page_config(page_title="AI予想 勝ちぱかくん (◎Python本命 × ◯Gemini本命 W軸版)", page_icon="logo.png", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #e0f7fa 0%, #ffffff 100%); }
    .block-container { padding-top: 3.5rem; padding-bottom: 2rem; }
    .section-header { font-size: 1.5rem; font-weight: bold; color: #2c3e50; margin: 1.2rem 0; border-bottom: 2px solid #ecf0f1; padding-bottom: 6px; }
    .kachi-table { width: 100%; border-collapse: collapse; background-color: #ffffff; white-space: nowrap; font-size: 16px; }
    .kachi-table th { padding: 12px 10px; text-align: center; background: #f8f9fa; border-bottom: 2px solid #dee2e6; font-size: 16px; font-weight: bold; }
    .kachi-table td { padding: 10px 8px; text-align: center; border-bottom: 1px solid #f1f3f5; font-size: 16px; }
    
    .badge-mark { color: #fff; padding: 5px 10px; border-radius: 6px; font-weight: bold; display: inline-block; min-width: 50px; font-size: 15px; }
    .badge-honmei { background: #e74c3c; } .badge-taikou { background: #3498db; }
    .badge-tana { background: #2ecc71; } .badge-renka { background: #f39c12; }
    .badge-chuu { background: #e67e22; } .badge-keshi { background: #e0e0e0; color: #7f8c8d; }
    
    .multiplier-up { color: #e74c3c; font-weight: bold; }
    .multiplier-down { color: #3498db; font-weight: bold; }
    .multiplier-flat { color: #7f8c8d; }

    .sense-card { background-color: #ffffff; border-left: 6px solid #8e44ad; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
    .sense-title { font-size: 1.2rem; font-weight: bold; color: #8e44ad; margin-bottom: 8px; }
    .gemini-view-card { background-color: #f0f8ff; border-left: 5px solid #3498db; padding: 16px 20px; border-radius: 5px; margin-bottom: 20px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
    .gemini-view-title { color: #2980b9; font-size: 1.2rem; font-weight: bold; margin-bottom: 8px; }
    .gemini-view-text { font-size: 15px; color: #333; line-height: 1.6; margin: 0; }
    
    .shinba-badge { background-color: #e67e22; color: white; padding: 3px 8px; border-radius: 4px; font-size: 13px; font-weight: bold; margin-left: 8px; vertical-align: middle; }
    .age2-badge { background-color: #16a085; color: white; padding: 3px 8px; border-radius: 4px; font-size: 13px; font-weight: bold; margin-left: 8px; vertical-align: middle; }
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
        ge=0.65, le=1.45,
        description="コース適性・調教・前走内容に基づく乗算倍率（0.65〜1.45）。"
    )
    短評: str = Field(
        description="計算内訳（例: 基準1.00 +東京ダ外枠0.15 +調教加速0.15 = 1.30）と物理的・定性的理由。"
    )

class RaceCoefficientResult(BaseModel):
    summary: str = Field(
        description="レース条件（競馬場×芝ダ×距離×開催日数）の物理バイアスと、Gemini本命(◯)・激走穴馬(注)の狙い目統括（250文字以内）"
    )
    coefficients: List[HorseCoefficient] = Field(
        description="出走全頭分の補正係数リスト（全頭必須・欠落厳禁）"
    )

# ==========================================
# 🧠 システムプロンプト（W本命：◎Python本命 × ◯Gemini本命 設計）
# ==========================================
base_system_instruction = """
# 役割定義
あなたは統計モデル（Python）が算出したベース勝率に対し、以下の【厳密な加減算計算式】に基づいて各馬の補正倍率を付与し、**「Gemini側の本命（◯）および中穴の激走候補」**を発掘する定量トラックマンAIです。
【システム仕様】：本システムでは「Pythonの1位（◎）」は自動的に軸の1頭目として確保されています。そのため、あなたは気兼ねなく「不安のある人気馬の減点（0.65〜0.85）」と「調教・枠・前走内容が噛み合う中穴の積極引き上げ（1.25〜1.45）」を行い、本当に妙味のある『◯（Gemini本命）』を選び出してください。

# 【補正係数の厳密な計算式】（全頭 基準値 1.00 スタート）
補正係数 = 1.00 + (①コース枠脚質) + (②調教ラップ) + (③前走不利) + (④斤量差分)
※最終倍率は【0.65 〜 1.45】の範囲で採点せよ。

## ① 競馬場 × 芝/ダ × 距離 × 開催日数 物理バイアス補正
- **東京（長直線）**: 差し・追い込み馬に加点（+0.12〜0.15） / ダート1600mは外枠（6〜8枠）先行に加点（+0.12〜0.15）、内枠差し減点（-0.08）
- **京都（下り坂）**: 持続ラップ型に加点（+0.12〜0.15） / ダートは内枠（1〜4枠）先行に加点（+0.12〜0.15）、大外枠差し減点（-0.08）
- **小回り（福島・小倉・函館・札幌等）**: 4角4番手以内の内〜中枠（1〜5枠）先行馬に加点（+0.12〜0.15）、後方一気減点（-0.08）
- **開催日数の考慮**: 開幕週（1〜2日目）は内枠・先行有利をやや強め、開催後半（6日目以降）は外差し・タフ馬場適性も考慮せよ。
※必ずデータの「枠番」を確認して内枠・外枠を判定すること。

## ② 調教ラップ・調教評価
- `🔥【極限加速】`: +0.15 〜 +0.18
- 加速 (`差: -0.2s以下`): +0.08 〜 +0.12（調教評価A・Bなら積極的に評価）
- 維持: ±0.00（ただし調教評価A・Bでラップ加速傾向なら微加点可）
- 減速 (`明確な失速`): -0.10 〜 -0.15（危険信号。必ず0.95以下に落とせ）

## ③ 前走内容・展開バイアス評価
- 展開不利（大外回し・出遅れ・後方から「前走上がり順位1〜3位」で差し損ね）からの巻き返し: +0.12 〜 +0.15
- `⚠️【休養明け/初出走】`: -0.05 〜 -0.08

## ④ 斤量差分評価
- `【減量恩恵】` または最軽量: +0.08 〜 +0.10
- `【59kg以上の酷量】` または前走比急増: -0.10 〜 -0.15
"""

shinba_addon = """
# 【特注モード：新馬戦（過去走なし）】
- Python勝率は参考値とし、調教ラップの絶対時計・調教評価と血統コース適性のみから採点せよ。
"""

age2_addon = """
# 【特注モード：2歳戦（未勝利・1勝クラス）— 成長重視】
- コースバイアス（①）を ±0.06〜0.08 と控えめにし、②調教ラップでの「🔥極限加速」や調教評価A/Bの加速良化の加点幅を +0.18 まで引き上げて成長度を高く評価せよ。
"""

old_horse_addon = """
# 【特注モード：3歳以上（古馬戦・特別・重賞）— 中穴発掘】
- 過去走（上がり順位含む）・調教・コース枠バイアスを採点し、好材料が重なった中穴を遠慮なく引き上げよ。
"""

# ==========================================
# 💾 保存・読込ヘルパー関数（絶対パス固定）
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
# 🔧 前処理ヘルパー関数
# ==========================================
def format_umaban(m_val, placeholder="未定"):
    """仮馬番（90以上）や欠損値を安全に判定して整形する"""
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
    """枠番を安全に整形する"""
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
        if "新馬" in r_name_str or "未勝利" in r_name_str:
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
            # 修正：加速ラップを踏んでいる馬を誤って減速扱いしない（明確な失速のみ減速）
            is_decel = (diff >= 0.4) or (final_1f >= 13.0 and diff > 0.0)
        else:
            if last_3f <= w_ex_3f and final_1f <= w_ex_1f and diff <= w_ex_diff:
                is_extreme = True
            elif last_3f <= w_gd_3f and final_1f <= w_gd_1f and diff <= w_gd_diff:
                is_good_accel = True
            # 修正：ウッド/CWも明確な失速のみ減速扱い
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

def parse_past_race_stats(order_str, passage_str, agari_str, agari_rank=None, past_tousuu=None, interval_str="", is_shinba=False):
    if is_shinba or pd.isna(order_str) or str(order_str).strip() in ['-', 'nan', 'NaN', '']:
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

def format_weight_analysis(kinryo_val, min_w, max_w, avg_w, has_weight_gap, past1_w=None, past2_w=None, order_str="", is_shinba=False):
    tags = []
    is_good_prev = str(order_str).strip() in ['1着', '2着']
    try:
        if pd.notna(past1_w) and str(past1_w).strip() not in ["", "nan"]:
            diff_p1 = round(kinryo_val - float(past1_w), 1)
            if not is_shinba and diff_p1 <= -2.0:
                tags.append(f"【前走比 {diff_p1:+.1f}kg: 減量恩恵】")
            elif diff_p1 >= 3.0 and not is_good_prev:
                tags.append(f"【急激な重量増】")
    except Exception:
        pass

    if has_weight_gap:
        if kinryo_val >= 59.0:
            tags.append(f"【59kg以上の酷量】")
        elif kinryo_val == min_w and (max_w - min_w) >= 3.0:
            if not is_shinba:
                tags.append(f"【ハンデ最軽量】")
            
    return f"斤量:{kinryo_val:.1f}kg " + " ".join(tags)

def clean_name(text):
    if pd.isna(text):
        return ""
    s = unicodedata.normalize('NFKC', str(text))
    return re.sub(r'[\s・･.\-ー_]+', '', s).strip().upper()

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
    df['win_prob'] = df['馬名_clean'].map(lambda x: horse_preds.get(x, {}).get('win_prob', 0.1))

    # CSV側で「不明」の推測脚質を app_cache.pkl 側のデータで補完
    def fill_kyakushitsu(row):
        curr = row.get('推測脚質', '不明')
        if curr != '不明':
            return curr
        cp_k = horse_preds.get(row['馬名_clean'], {}).get('推測脚質', '')
        return normalize_kyakushitsu(cp_k)
    df['推測脚質'] = df.apply(fill_kyakushitsu, axis=1)

    df = df.sort_values(by=['win_prob'], ascending=False).reset_index(drop=True)

    mark_list = ['◎', '◯', '▲', '△', '☆']
    df['初期印'] = [mark_list[i] if i < len(mark_list) else '消' for i in range(len(df))]

    try:
        race_day = int(target_key[8:10])
    except Exception:
        race_day = 1

    return df, race_day

# ==========================================
# 🧠 コア計算＆Gemini実行関数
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
    
    res_df, race_day = render_race_predictions(t_id)
    if res_df is None:
        return None

    is_shinba = "新馬" in str(display_race_name) or (res_df['前走着順'].isna().all() if '前走着順' in res_df.columns else False)
    is_age2 = (not is_shinba) and ("2歳" in str(display_race_name) or (res_df['age'].max() == 2 if 'age' in res_df.columns else False))

    if is_shinba:
        active_system_instruction = base_system_instruction + "\n" + shinba_addon
        mode_label = "新馬戦モード"
    elif is_age2:
        active_system_instruction = base_system_instruction + "\n" + age2_addon
        mode_label = "2歳戦モード"
    else:
        active_system_instruction = base_system_instruction + "\n" + old_horse_addon
        mode_label = "3歳以上・古馬戦モード"

    total_horses = len(res_df)

    weights = res_df['斤量'].astype(float)
    min_w = float(weights.min())
    max_w = float(weights.max())
    avg_w = float(weights.mean())
    has_weight_gap = (max_w - min_w) >= 0.5

    res_df['chokyo_summary'] = [
        parse_training_lap_stats(r.get('調教タイム'), display_race_name, r.get('調教評価'))
        for _, r in res_df.iterrows()
    ]
    res_df['weight_info'] = [
        format_weight_analysis(float(r.get('斤量', 55.0)), min_w, max_w, avg_w, has_weight_gap, r.get('前走斤量'), r.get('前々走斤量'), r.get('前走着順', ''), is_shinba=is_shinba)
        for _, r in res_df.iterrows()
    ]

    table_summary = []
    for i, (_, r) in enumerate(res_df.iterrows()):
        display_waku = format_waku(r.get('枠番'))
        display_m = format_umaban(r.get('馬番'), placeholder="未定")
        win_val = float(r.get('win_prob', 0)) * 100
        weight_info = r['weight_info']
        jockey_val = str(r.get('騎手', '-'))
        kyakushitsu_val = str(r.get('推測脚質', '不明'))
        sire = str(r.get('父', '不明'))
        bms = str(r.get('母父', '不明'))
        blood_info = f"血統: 父[{sire}] 母父[{bms}]"
        chokyo_summary = r['chokyo_summary']
        
        past_summary = parse_past_race_stats(
            order_str=r.get('前走着順', '-'),
            passage_str=r.get('前走通過順', '-'),
            agari_str=r.get('前走上がり3F', '-'),
            agari_rank=r.get('前走上がり順位', None),
            past_tousuu=r.get('前走頭数', None),
            interval_str=r.get('間隔', ''),
            is_shinba=is_shinba
        )
        
        python_prob_str = "Python勝率:(新馬戦のため無効)" if is_shinba else f"Python勝率:{win_val:.1f}%"
        info = (f"枠番:{display_waku} | 馬番:{display_m} | 馬名:{r.get('馬名','')} | {python_prob_str} | {weight_info} | "
                f"脚質:{kyakushitsu_val} | 騎手:{jockey_val} | {blood_info} | "
                f"前走:{past_summary} | 調教分析:{chokyo_summary}")
        table_summary.append(info)

    prompt = f"""
以下の出走馬データに基づき、指示に従って全出走馬の補正係数と理由を出力してください。
※『◎（Python本命）』はシステム側で既に確保されているため、あなたは調教・枠・前走内容が噛み合う中穴を積極的に引き上げ、最も妙味のある『◯（Gemini本命）』と『注（激走穴馬）』を導き出してください。

【適用評価モード】: {mode_label}
【対象レース】: {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 ({surface_info}{distance_info}m / 開催{race_day}日目)
【出走頭数】: {total_horses}頭
【斤量条件】: {"【全頭同斤量（斤量差なし）】" if not has_weight_gap else f"【斤量差あり（ハンデ/別定）】最軽量:{min_w:.1f}kg 〜 最重量:{max_w:.1f}kg (最大格差:{max_w-min_w:.1f}kg)"}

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
                    temperature=0.1,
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
    # 重複馬名によるマージ崩れを防止
    coeff_df_clean = (
        coeff_df[['馬名_clean', '補正係数', '短評']]
        .dropna(subset=['馬名_clean'])
        .drop_duplicates(subset=['馬名_clean'], keep='first')
    )
    
    merged = pd.merge(res_df, coeff_df_clean, on='馬名_clean', how='left')
    merged['補正係数'] = merged['補正係数'].fillna(1.0)
    merged['短評'] = merged['短評'].fillna('データ保留')
    
    clipped_coeffs = []
    for _, r in merged.iterrows():
        mult = float(r.get('補正係数', 1.0))
        c_tag = str(r.get('chokyo_summary', ''))
        if mult < 0.65:
            mult = 0.65
        if mult > 1.45:
            mult = 1.45
        if "減速" in c_tag and mult > 0.95:
            mult = 0.95
        clipped_coeffs.append(mult)
    merged['補正係数'] = clipped_coeffs

    # ==========================================
    # 💥 W本命（◎＝Python本命 / ◯＝Gemini本命）選出ロジック
    # ==========================================
    merged['オッズ'] = pd.to_numeric(merged['オッズ'], errors='coerce').fillna(0.0)
    
    if is_shinba:
        merged['bonus_pct'] = 0.0
        merged['raw_final'] = merged['補正係数']
        merged['final_prob'] = merged['raw_final'] / merged['raw_final'].sum()
        merged = merged.sort_values(by='final_prob', ascending=False).reset_index(drop=True)
        
        final_marks = ['消'] * len(merged)
        marks = ['◎', '◯', '▲', '△']
        for idx in range(min(len(marks), len(merged))):
            final_marks[idx] = marks[idx]
        merged['最終印'] = final_marks
    else:
        python_honmei_clean = res_df.iloc[0]['馬名_clean']
        
        raw_finals = []
        bonuses = []
        for _, r in merged.iterrows():
            base_p = float(r['win_prob'])
            mult = float(r['補正係数'])
            mark = r['初期印']
            
            # 修正：印内（◎〜☆）は常に掛け算。印外（消）も減点時（<1.0）は掛け算で正しく落とし、高評価時（>=1.0）のみ中穴上乗せボーナスを適用
            if mark != '消' or mult < 1.0:
                raw_finals.append(base_p * mult)
                bonuses.append(0.0)
            else:
                bonus_val = 0.0
                if mult >= 1.30:
                    bonus_val = 0.08
                elif mult >= 1.20:
                    bonus_val = 0.05
                elif mult >= 1.10:
                    bonus_val = 0.025
                raw_finals.append(base_p + bonus_val)
                bonuses.append(bonus_val * 100)
                
        merged['raw_final'] = raw_finals
        merged['bonus_pct'] = bonuses
        merged['final_prob'] = merged['raw_final'] / merged['raw_final'].sum()
        
        gemini_sorted = merged.sort_values(by='final_prob', ascending=False).reset_index(drop=True)
        
        gemini_candidates = gemini_sorted[gemini_sorted['馬名_clean'] != python_honmei_clean].reset_index(drop=True)
        gemini_honmei_clean = gemini_candidates.iloc[0]['馬名_clean'] if len(gemini_candidates) > 0 else ""
        
        rest_candidates = gemini_candidates.iloc[1:].reset_index(drop=True)
        tanana_clean = rest_candidates.iloc[0]['馬名_clean'] if len(rest_candidates) > 0 else ""
        renka_clean = rest_candidates.iloc[1]['馬名_clean'] if len(rest_candidates) > 1 else ""
        
        top4_cleans = {python_honmei_clean, gemini_honmei_clean, tanana_clean, renka_clean}
        outsiders = gemini_sorted[~gemini_sorted['馬名_clean'].isin(top4_cleans)].copy()
        
        chuu_clean = ""
        best_chuu_score = -1.0
        for _, row_o in outsiders.iterrows():
            mult = float(row_o.get('補正係数', 1.0))
            c_tag = str(row_o.get('chokyo_summary', ''))
            odds_o = float(row_o.get('オッズ', 0.0))
            if mult >= 1.25 and (8.0 <= odds_o <= 50.0):
                score = mult * (1.2 if "加速" in c_tag else 1.0)
                if score > best_chuu_score:
                    best_chuu_score = score
                    chuu_clean = row_o['馬名_clean']
        
        def assign_mark(m_clean):
            if m_clean == python_honmei_clean:
                return '◎'
            elif m_clean == gemini_honmei_clean:
                return '◯'
            elif m_clean == tanana_clean:
                return '▲'
            elif m_clean == renka_clean:
                return '△'
            elif m_clean == chuu_clean:
                return '注'
            return '消'
        
        merged['最終印'] = merged['馬名_clean'].apply(assign_mark)
        
        mark_order = {'◎': 0, '◯': 1, '▲': 2, '△': 3, '注': 4, '消': 5}
        merged['mark_rank'] = merged['最終印'].map(mark_order)
        merged = merged.sort_values(by=['mark_rank', 'final_prob'], ascending=[True, False]).drop(columns=['mark_rank']).reset_index(drop=True)

    # ==========================================
    # 🎟 最終買い目生成（見送り・トリガミカットなし：全レース出力）
    # ==========================================
    def get_horse_info_by_mark(mk):
        sub = merged[merged['最終印'] == mk]
        if sub.empty:
            return None
        row_h = sub.iloc[0]
        u_fmt = format_umaban(row_h.get('馬番'), placeholder="-")
        ninki = int(float(row_h['人気'])) if pd.notna(row_h.get('人気')) else 99
        odds = float(row_h['オッズ']) if pd.notna(row_h.get('オッズ')) else 99.9
        return {
            'mark': mk,
            'umaban': u_fmt,
            'name': row_h['馬名'],
            'ninki': ninki,
            'odds': odds,
            'coeff': float(row_h.get('補正係数', 1.0)),
            'tanpyo': row_h.get('短評', '-')
        }

    h1 = get_horse_info_by_mark('◎')
    h2 = get_horse_info_by_mark('◯')
    h3 = get_horse_info_by_mark('▲')
    h4 = get_horse_info_by_mark('△')
    h_chuu = get_horse_info_by_mark('注')

    bet_status = "BUY"
    bet_reason = ""
    filtered_pairs_data = []
    cut_pairs_str = []

    axis_horses = [h for h in [h1, h2] if h is not None]
    target_horses = [h for h in [h1, h2, h3, h4, h_chuu] if h is not None]

    seen_pairs = set()
    for ax in axis_horses:
        for tg in target_horses:
            if ax['umaban'] == tg['umaban'] or ax['umaban'] == "-" or tg['umaban'] == "-":
                continue
            pair_key = tuple(sorted([ax['umaban'], tg['umaban']]))
            if pair_key not in seen_pairs:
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
            "人気": int(float(r['人気'])) if pd.notna(r.get('人気')) else 99,
            "オッズ": float(r['オッズ']) if pd.notna(r.get('オッズ')) else 99.9,
            "win_prob": float(r.get('win_prob', 0)),
            "補正係数": float(r.get('補正係数', 1.0)),
            "bonus_pct": float(r.get('bonus_pct', 0.0)),
            "final_prob": float(r.get('final_prob', 0)),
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
        "mode_label": mode_label,
        "is_shinba": bool(is_shinba),
        "summary": result.summary,
        "bet_status": bet_status,
        "bet_reason": bet_reason,
        "filtered_pairs": filtered_pairs_data,
        "cut_pairs_str": cut_pairs_str,
        "horses": horses_records
    }
    save_race_result(t_id, payload)
    return payload

def build_pairs_from_payload(payload):
    """過去保存データ（見送り判定だったもの含む）からも常にW本命フォーメーションを展開する"""
    pairs = payload.get('filtered_pairs', [])
    if pairs:
        return pairs
    picked = {h['最終印']: h for h in payload.get('horses', []) if h.get('最終印') != '消'}
    axes = [picked[k] for k in ['◎', '◯'] if k in picked]
    targets = [picked[k] for k in ['◎', '◯', '▲', '△', '注'] if k in picked]
    out = []
    seen = set()
    for ax in axes:
        for tg in targets:
            if ax['馬番'] == tg['馬番'] or ax['馬番'] in ("-", "未定") or tg['馬番'] in ("-", "未定"):
                continue
            key = tuple(sorted([ax['馬番'], tg['馬番']]))
            if key not in seen:
                seen.add(key)
                out.append({
                    "a_mark": ax['最終印'], "a_umaban": ax['馬番'], "a_name": ax['馬名'], "a_ninki": ax['人気'],
                    "b_mark": tg['最終印'], "b_umaban": tg['馬番'], "b_name": tg['馬名'], "b_ninki": tg['人気']
                })
    return out

# ==========================================
# 📝 ブログ記事・一括出力テキスト生成関数
# ==========================================
def build_daily_export_text(day_label, day_df, saved_all=None):
    if saved_all is None:
        saved_all = load_saved_results()
    lines = [f"【{day_label} 勝ちぱかくん AI予想 確定データ一覧】", "=" * 50, ""]
    
    for place in day_df['place_name'].unique():
        place_df = day_df[day_df['place_name'] == place]
        lines.append(f"■■■ {place}競馬場 ■■■")
        for r_num in sorted(place_df['r_num'].unique()):
            r_sub = place_df[place_df['r_num'] == r_num]
            r_id = str(r_sub['race_id'].iloc[0])
            r_name = str(r_sub['race_name'].iloc[0]).strip()
            surf = str(r_sub['surface'].iloc[0]).strip()
            dist = str(r_sub['distance'].iloc[0]).strip()
            
            if "新馬" in r_name or "障害" in r_name or surf == "障":
                continue
                
            lines.append(f"\n【{place}{r_num}R】{r_name}（{surf}{dist}m）")
            if r_id not in saved_all:
                lines.append("  ※未生成（一括生成ボタンを押してください）")
                continue
                
            res = saved_all[r_id]
            pairs = build_pairs_from_payload(res)
            if pairs:
                pair_txts = [f"{p['a_mark']}{p['a_umaban']}-{p['b_mark']}{p['b_umaban']}({p['a_ninki']}×{p['b_ninki']}人気)" for p in pairs]
                lines.append(f"  買い目（馬連 {len(pairs)}点）: {', '.join(pair_txts)}")
            else:
                lines.append("  買い目：枠順未確定のため馬番展開待ち")
            
            picked = [h for h in res['horses'] if h['最終印'] != '消']
            for h in picked:
                ninki_s = f"{h['人気']}人気 {h['オッズ']:.1f}倍" if h['人気'] != 99 else "-"
                lines.append(f"  {h['最終印']} {h['馬番']} {h['馬名']} ({ninki_s} | 元:{h['win_prob']*100:.1f}% -> 補正後:{h['final_prob']*100:.1f}% | 係数:×{h['補正係数']:.2f}) : {h['短評']}")
            lines.append(f"  [総括] {res['summary']}")
        lines.append("")
    return "\n".join(lines)

def generate_base_table(disp_df, is_shinba=False):
    html = "<div class='table-container'><table class='kachi-table'>"
    init_prob_header = "Python参考値" if is_shinba else "Pythonベース勝率"
    init_mark_header = "Python初期順位"
    html += f"<tr><th>枠番</th><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>オッズ</th><th>斤量</th><th>騎手</th><th>{init_prob_header}</th><th>{init_mark_header}</th></tr>"
    for _, r in disp_df.iterrows():
        display_waku = format_waku(r.get('枠番'))
        display_umaban = format_umaban(r.get('馬番'), placeholder="未定")
        win_val = float(r.get('win_prob', 0)) * 100
        kinryo_val = float(r.get('斤量', 55.0))
        mark = r.get('初期印', '消')
        ninki_disp = f"{int(float(r['人気']))}人気" if pd.notna(r.get('人気')) else "-"
        odds_disp = f"{float(r['オッズ']):.1f}" if pd.notna(r.get('オッズ')) else "-"
        prob_disp = f"<span style='color:#7f8c8d;'>({win_val:.1f}%)</span>" if is_shinba else f"<b>{win_val:.1f}%</b>"
        mark_disp = f"<span class='badge-mark badge-keshi'>-</span>" if is_shinba else f"<span class='badge-mark {get_badge_class(mark)}'>{mark}</span>"
        html += f"<tr><td><b>{display_waku}</b></td><td><b>{display_umaban}</b></td><td style='text-align:left; font-weight:bold;'>{r.get('馬名', '-')}</td>"
        html += f"<td>{ninki_disp}</td><td>{odds_disp}</td><td>{kinryo_val:.1f}kg</td><td>{r.get('騎手', '-')}</td><td>{prob_disp}</td><td>{mark_disp}</td></tr>"
    html += "</table></div>"
    return html

def generate_fusion_table_from_payload(payload):
    is_shinba = payload['is_shinba']
    html = "<div class='table-container'><table class='kachi-table'>"
    if is_shinba:
        html += "<tr><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>Gemini評価値</th><th>最終印</th><th style='text-align:left; min-width: 420px;'>Gemini単独評価根拠 (調教・血統・馬場適性)</th></tr>"
    else:
        html += "<tr><th>初期印</th><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>元勝率</th><th>Gemini倍率 / ボーナス</th><th>補正後勝率</th><th>最終印</th><th style='text-align:left; min-width: 380px;'>補正理由 (物理・定性根拠)</th></tr>"
        
    for h in payload['horses']:
        f_mark = h['最終印']
        b_mark = h['初期印']
        w_base = h['win_prob'] * 100
        w_final = h['final_prob'] * 100
        mult = h['補正係数']
        bonus = h['bonus_pct']
        ninki_disp = f"{h['人気']}人気 ({h['オッズ']:.1f}倍)" if h['人気'] != 99 else "-"
        
        if is_shinba:
            mult_str = f"<span class='multiplier-up'>★ {mult:.2f}</span>" if mult >= 1.15 else (f"<span class='multiplier-down'>▼ {mult:.2f}</span>" if mult <= 0.85 else f"<span class='multiplier-flat'>- {mult:.2f}</span>")
            html += f"<tr><td><b>{h['馬番']}</b></td><td style='text-align:left; font-weight:bold;'>{h['馬名']}</td><td>{ninki_disp}</td><td>{mult_str}</td><td><span class='badge-mark {get_badge_class(f_mark)}'>{f_mark}</span></td><td style='text-align:left; font-size:14px; white-space:normal; line-height:1.5; padding: 10px; color:#2c3e50;'>{h['短評']}</td></tr>"
        else:
            if b_mark == '消':
                if mult < 1.0:
                    mult_str = f"<span class='multiplier-down'>減点 ×{mult:.2f} ⬇</span>"
                elif bonus > 0:
                    mult_str = f"<span class='multiplier-up' style='color:#e67e22;'>ボーナス +{bonus:.1f}%</span> (評価 ×{mult:.2f})"
                else:
                    mult_str = f"<span class='multiplier-flat'>- (評価 ×{mult:.2f})</span>"
            else:
                mult_str = f"<span class='multiplier-up'>乗算 ×{mult:.2f} ⬆</span>" if mult >= 1.15 else (f"<span class='multiplier-down'>乗算 ×{mult:.2f} ⬇</span>" if mult <= 0.85 else f"<span class='multiplier-flat'>乗算 ×{mult:.2f}</span>")
            html += f"<tr><td><span class='badge-mark {get_badge_class(b_mark)}'>{b_mark}</span></td><td><b>{h['馬番']}</b></td><td style='text-align:left; font-weight:bold;'>{h['馬名']}</td><td>{ninki_disp}</td><td>{w_base:.1f}%</td><td>{mult_str}</td><td><b style='color:#e74c3c; font-size:17px;'>{w_final:.1f}%</b></td><td><span class='badge-mark {get_badge_class(f_mark)}'>{f_mark}</span></td><td style='text-align:left; font-size:14px; white-space:normal; line-height:1.5; padding: 10px; color:#2c3e50;'>{h['短評']}</td></tr>"
    html += "</table></div>"
    return html

def display_saved_payload(payload):
    st.markdown(f"""
    <div class='gemini-view-card'>
        <div class='gemini-view-title'>📝 トラックマンGeminiのレース物理バイアス統括 ({payload['mode_label']})</div>
        <p class='gemini-view-text'>{payload['summary']}</p>
    </div>
    """, unsafe_allow_html=True)

    picked = {h['最終印']: h for h in payload['horses'] if h['最終印'] != '消'}
    h1 = picked.get('◎')
    h2 = picked.get('◯')
    h_chuu = picked.get('注')
    filtered_pairs = build_pairs_from_payload(payload)
    total_points = len(filtered_pairs)

    u1_disp = f"◎{h1['馬番']}({h1['馬名']})" if h1 else "-"
    u2_disp = f"◯{h2['馬番']}({h2['馬名']})" if h2 else "-"
    chuu_alert = f"<div style='font-size: 14px; color: #7f8c8d; margin-top: 6px;'>🔥 <b>激走穴馬[注]稼働</b>: <b>{h_chuu['馬名']}（注{h_chuu['馬番']} / {h_chuu['人気']}人気）</b> — {h_chuu['短評']}</div>" if h_chuu else ""

    if filtered_pairs:
        buy_lines = [
            f"・<b>{p['a_mark']}{p['a_umaban']} ({p['a_name']}) － {p['b_mark']}{p['b_umaban']} ({p['b_name']})</b> <span style='font-size:13px; color:#7f8c8d;'>[{p['a_ninki']}人気×{p['b_ninki']}人気]</span>"
            for p in filtered_pairs
        ]
        pairs_html = "<br>".join(buy_lines)
        title_str = f"🎟 算出買い目：W本命・馬連フォーメーション（{total_points}点）"
    else:
        pairs_html = "<span style='color:#7f8c8d;'>枠順未確定のため馬番展開待ち（枠順確定後に再計算してください）</span>"
        title_str = "🎟 算出買い目：枠順確定待ち"

    st.markdown(f"""
    <div class='sense-card'>
        <div class='sense-title'>{title_str}</div>
        <div style='font-size: 15px; color: #2c3e50; line-height: 1.8;'>
            🎯 <b>1列目（W本命）</b>： <b>{u1_disp} [Python本命], {u2_disp} [Gemini本命]</b><br>
            <div style='margin: 8px 0; padding: 10px 14px; background-color: #f8f9fa; border-radius: 6px;'>
                {pairs_html}
            </div>
        </div>
        {chuu_alert}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"<div class='section-header'>🔥 2. W本命ハイブリッド再評価結果 ({payload['mode_label']})</div>", unsafe_allow_html=True)
    st.markdown(generate_fusion_table_from_payload(payload), unsafe_allow_html=True)

def clear_all_caches():
    st.cache_data.clear()

# ==========================================
# 🎯 画面表示
# ==========================================
st.sidebar.button("🔄 画面リロード", on_click=clear_all_caches, use_container_width=True)
st.sidebar.caption(f"保存先: `{RESULTS_STORE_FILE}`")

col_logo, col_main = st.columns([1, 4])
if os.path.exists(LOGO_FILE):
    with col_logo:
        st.image(LOGO_FILE, use_container_width=True)

with col_main:
    st.markdown("<div class='section-header' style='margin-top: 0;'>🎯 レース選択 & 日別一括生成</div>", unsafe_allow_html=True)
    if df_future.empty:
        st.warning("出馬表データがありません。")
        st.stop()

    dates = sorted(df_future['day_label'].unique())
    sel_date = st.radio("開催日", dates, horizontal=True, label_visibility="collapsed")
    day_df = df_future[df_future['day_label'] == sel_date]
    saved_all_current = load_saved_results()
    safe_date = re.sub(r'[\\/:*?"<>|()]', '_', sel_date)
    txt_filename = os.path.join(BASE_DIR, f"blog_export_{safe_date}.txt")

    # ==========================================
    # 🚀 日別一括生成＆自動保存バー
    # ==========================================
    col_batch1, col_batch2 = st.columns([2, 1])
    with col_batch1:
        if st.button(f"🚀 【{sel_date}】未生成レースを一括生成＆自動保存（新馬・障害除外）", type="primary", use_container_width=True):
            if not GEMINI_API_KEY:
                st.error("【設定エラー】GEMINI_API_KEYが設定されていません。")
                st.stop()
            
            target_rids = []
            for place in day_df['place_name'].unique():
                p_df = day_df[day_df['place_name'] == place]
                for r_num in sorted(p_df['r_num'].unique()):
                    r_sub = p_df[p_df['r_num'] == r_num]
                    r_name = str(r_sub['race_name'].iloc[0]).strip()
                    surf = str(r_sub['surface'].iloc[0]).strip()
                    rid = str(r_sub['race_id'].iloc[0])
                    if "新馬" in r_name or "障害" in r_name or surf == "障":
                        continue
                    if rid in saved_all_current:
                        continue
                    target_rids.append((place, r_num, r_name, rid))
            
            if not target_rids:
                st.success(f"✅ 【{sel_date}】対象全レースは既に生成済みです！")
            else:
                prog = st.progress(0)
                status_txt = st.empty()
                for idx, (pl, rn, rnm, rid) in enumerate(target_rids):
                    status_txt.info(f"⏳ ({idx+1}/{len(target_rids)}) {pl}{rn}R 【{rnm}】 を鑑定＆自動保存中...（レート制限回避のため4秒間隔で実行）")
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
                
                status_txt.success(f"✅ 【{sel_date}】残り{len(target_rids)}レースの生成・自動保存が完了しました！（保存先: {txt_filename}）")
                st.rerun()

    export_txt_now = build_daily_export_text(sel_date, day_df, saved_all_current)
    with col_batch2:
        st.download_button(
            label=f"📥 【{sel_date}】一括テキストDL",
            data=export_txt_now,
            file_name=f"blog_export_{safe_date}.txt",
            mime="text/plain",
            use_container_width=True
        )

    with st.expander(f"📋 【{sel_date}】一括出力テキスト確認（ここをコピーしてチャットに貼れば100%一致）", expanded=False):
        st.text_area("確定買い目・全印データ", value=export_txt_now, height=300, label_visibility="collapsed")

    places = day_df['place_name'].unique()
    place_tabs = st.tabs([f"📍 {p}" for p in places])
    for i, place in enumerate(places):
        with place_tabs[i]:
            place_df = day_df[day_df['place_name'] == place]
            races = sorted(place_df['r_num'].unique())
            for j in range(0, len(races), 6):
                cols = st.columns(6)
                for k in range(6):
                    if j + k < len(races):
                        r = races[j + k]
                        r_df = place_df[place_df['r_num'] == r]
                        r_id = str(r_df['race_id'].iloc[0])
                        r_name = str(r_df.get('race_name', pd.Series([''])).iloc[0]).strip()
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
    
    res_df, race_day = render_race_predictions(t_id)
    
    is_shinba = "新馬" in str(display_race_name) or (res_df['前走着順'].isna().all() if res_df is not None and '前走着順' in res_df.columns else False)
    is_age2 = (not is_shinba) and ("2歳" in str(display_race_name) or (res_df['age'].max() == 2 if res_df is not None and 'age' in res_df.columns else False))

    if is_shinba:
        mode_badge_html = "<span class='shinba-badge'>🐴 新馬戦モード</span>"
        mode_label = "新馬戦モード"
    elif is_age2:
        mode_badge_html = "<span class='age2-badge'>🌱 2歳戦モード (◎Python本命 × ◯Gemini本命)</span>"
        mode_label = "2歳戦モード"
    else:
        mode_badge_html = "<span class='old-badge'>🔥 3歳以上・古馬戦モード (◎Python本命 × ◯Gemini本命)</span>"
        mode_label = "3歳以上・古馬戦モード"

    st.markdown(f"<h2>🚀 {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 {mode_badge_html} <span style='font-size:18px; color:#7f8c8d;'>({surface_info}{distance_info}m / 開催{race_day}日目)</span></h2>", unsafe_allow_html=True)
    
    if res_df is not None:
        st.markdown("<div class='section-header'>📊 1. Pythonベース地力スコア（◎Python本命決定）</div>", unsafe_allow_html=True)
        st.markdown(generate_base_table(res_df, is_shinba=is_shinba), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        if t_id in saved_all_current:
            display_saved_payload(saved_all_current[t_id])
            if st.button(f"🔄 このレースのみ再計算して上書き保存（{mode_label}）", key=f"regen_{t_id}"):
                with st.spinner("🧠 再計算中..."):
                    payload = run_gemini_for_race(t_id)
                    if payload:
                        saved_after = load_saved_results()
                        with open(txt_filename, "w", encoding="utf-8") as f:
                            f.write(build_daily_export_text(sel_date, day_df, saved_after))
                        st.rerun()
        else:
            btn_label = f"⚡ W本命（◎Python × ◯Gemini）馬連フォーメーション生成＆自動保存（{mode_label}）"
            if st.button(btn_label, type="primary", use_container_width=True):
                if not GEMINI_API_KEY:
                    st.error("【設定エラー】GEMINI_API_KEYが設定されていません。")
                    st.stop()
                with st.spinner(f"🧠 Geminiが【{mode_label}】で◯（Gemini本命）と中穴激走馬を鑑定＆自動保存中..."):
                    payload = run_gemini_for_race(t_id)
                    if payload:
                        saved_after = load_saved_results()
                        with open(txt_filename, "w", encoding="utf-8") as f:
                            f.write(build_daily_export_text(sel_date, day_df, saved_after))
                        st.rerun()
