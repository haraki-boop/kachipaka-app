import os
import re
import json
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
st.set_page_config(page_title="AI予想 勝ちぱかくん (大穴ボーナス特化・馬連4点版)", page_icon="logo.png", layout="wide")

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
    .badge-ana { background: #9b59b6; } .badge-chuu { background: #e67e22; } .badge-keshi { background: #e0e0e0; color: #7f8c8d; }
    
    .multiplier-up { color: #e74c3c; font-weight: bold; }
    .multiplier-down { color: #3498db; font-weight: bold; }
    .multiplier-flat { color: #7f8c8d; }

    .sense-card { background-color: #ffffff; border-left: 6px solid #8e44ad; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
    .sense-title { font-size: 1.2rem; font-weight: bold; color: #8e44ad; }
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

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
FUTURE_CSV = "future_races.csv"
CACHE_FILE = "app_cache.pkl"

# ==========================================
# 📊 Pydanticによる係数出力スキーマ
# ==========================================
class HorseCoefficient(BaseModel):
    馬名: str = Field(description="評価対象の馬名（データと完全一致）")
    補正係数: float = Field(
        ge=0.5, le=1.6,
        description="コース適性・調教・前走内容に基づく乗算倍率。通常0.80〜1.45（危険馬のみ0.75以下）。"
    )
    短評: str = Field(
        description="計算内訳（例: 基準1.00 +東京ダ外枠0.15 +調教加速0.15 = 1.30）と物理的・定性的理由。"
    )

class RaceCoefficientResult(BaseModel):
    summary: str = Field(
        description="レース条件（競馬場×芝ダ×距離）の物理バイアスと、展開予想・狙い目の統括見解（300文字以内）"
    )
    coefficients: List[HorseCoefficient] = Field(
        description="出走全頭分の補正係数リスト（全頭必須・欠落厳禁）"
    )

# ==========================================
# 🧠 システムプロンプト（大穴ボーナス特化版）
# ==========================================
base_system_instruction = """
# 役割定義
あなたは統計モデル（Python）が算出したベース勝率に対し、以下の【厳密な加減算計算式】に基づいて各馬の乗算補正倍率を付与する「定量トラックマンAI」です。
【重要前提】：Pythonの1位（純正◎）は連対率63.2%の強力な軸です。あなたの補正係数が『0.88以下』になった場合のみロックが解除されます。
あなたの最大の任務は、Python勝率が低い「中穴・大穴（Python印『消』）」に対し、定性的な好材料（調教・不利巻返・コース適性）があれば**最大1.45倍までの高いレバレッジをかけて一気に上位へ引き上げること**です。逆に上位人気馬が順当な場合は 1.00〜1.08 程度に留めてください。

# 【補正係数の厳密な計算式】（全頭 基準値 1.00 スタート）
補正係数 = 1.00 + (①コース枠脚質) + (②調教ラップ) + (③前走不利) + (④斤量差分)
※最終倍率は【0.75 〜 1.45】の範囲で採点せよ。好材料が2つ以上重なる伏兵には迷わず 1.30〜1.45 を与えよ。

## ① 競馬場 × 芝/ダ × 距離 物理バイアス補正
- **東京（長直線・急坂）**:
  - 芝中長距離: 差し・追い込み馬に加点（+0.12〜0.15）
  - ダート1600m: 芝スタートを長く走れる【外枠（6〜8枠）】の先行・好位差しに加点（+0.12〜0.15）。
- **京都（下り坂・平坦直線）**:
  - 芝: 3〜4角下り坂で勢いに乗れる持続ラップ型に加点（+0.12〜0.15）。
  - ダート: 内枠（1〜4枠）先行馬に加点（+0.12〜0.15）。
- **福島・小回り**:
  - 芝ダ共通: 4角4番手以内で立ち回れる内〜中枠（1〜5枠）先行馬に加点（+0.12〜0.15）。

## ② 調教ラップ評価
Pythonの「調教分析」の物理数値のみで加減算：
- `🔥【極限加速】` タグあり: +0.12 〜 +0.18
- 加速 (`差: -0.2s 〜 -0.5s`): +0.08 〜 +0.12
- 維持 (`差: -0.1s 〜 +0.3s`): ±0.00
- 減速 (`差: +0.4s以上`): -0.06 〜 -0.10（トータル必ず 1.00 以下に抑えること）

## ③ 前走内容・展開バイアス評価
- 展開不利（例: 大外回し・出遅れから上がり最速）で今回巻き返し必至: +0.12 〜 +0.15
- `⚠️【休養明け/初出走】`: -0.03 〜 -0.05

## ④ 斤量差分評価
- `【減量恩恵】`（前走比 -2.0kg以上）または最軽量: +0.08 〜 +0.10
- `【59kg以上の酷量】` または前走から急激な増(+3.0kg以上): -0.06 〜 -0.10
"""

shinba_addon = """
# 【特注モード：新馬戦（過去走なし）】
- Python勝率は完全に無視し、調教ラップの絶対時計と血統コース適性のみから単独鑑定せよ。見習い騎手（減量恩恵）は勝負気配薄とみなし加点しない。
"""

age2_addon = """
# 【特注モード：2歳戦（未勝利・1勝クラス）— 成長重視】
- コースバイアス（①）を ±0.06〜0.08 と控えめにし、②調教ラップでの「🔥極限加速」や良化の加点幅を +0.18 まで引き上げて成長度を高く評価せよ。
"""

old_horse_addon = """
# 【特注モード：3歳以上（古馬戦・特別・重賞）— ヒモ穴発掘】
- 前走4着以下の伏兵に対し、①〜③のプラス要素が重なれば一気に 1.30〜1.45 へ引き上げよ。
"""

# ==========================================
# 🔧 前処理ヘルパー関数
# ==========================================
def parse_training_lap_stats(t_str, race_name):
    if not t_str or pd.isna(t_str) or str(t_str).strip() in ['-', 'nan', 'NaN', '']:
        return "調教データなし"
    
    s = str(t_str).strip()
    paren_vals = [float(x) for x in re.findall(r'\((\d+\.?\d*)\)', s)]
    outside_vals = [float(x) for x in re.findall(r'(?<!\()\b\d+\.?\d*\b(?!\))', s)]
    if not outside_vals:
        return "調教データなし"
    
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
        
        # クラス自動判定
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
        else:  # 2勝クラス以上
            w_ex_3f, w_ex_1f, w_ex_diff = 37.2, 11.4, -0.4
            w_gd_3f, w_gd_1f, w_gd_diff = 38.0, 11.7, -0.2
            h_ex_tt, h_ex_1f, h_ex_diff = 53.0, 12.0, -0.3
            h_gd_tt, h_gd_1f, h_gd_diff = 54.0, 12.3, -0.2
            
        if is_hanro:
            if total_time <= h_ex_tt and final_1f <= h_ex_1f and diff <= h_ex_diff:
                is_extreme = True
            elif total_time <= h_gd_tt and final_1f <= h_gd_1f and diff <= h_gd_diff:
                is_good_accel = True
        else:
            if last_3f <= w_ex_3f and final_1f <= w_ex_1f and diff <= w_ex_diff:
                is_extreme = True
            elif last_3f <= w_gd_3f and final_1f <= w_gd_1f and diff <= w_gd_diff:
                is_good_accel = True
            
        is_decel = (final_1f >= 12.5) or (diff >= 0.4)
        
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
            return f"[{course_type}] 全体:{total_time:.1f}s 終い:{final_1f:.1f}s (差:{diff:+.1f}s, {status}){gear_tag}"
        else:
            three_f_str = f"3F:{last_3f:.1f}s " if last_3f < 99.0 else ""
            return f"[{course_type}] {three_f_str}終い:{final_1f:.1f}s (差:{diff:+.1f}s, {status}){gear_tag}"
    else:
        return f"[{course_type}] 全体:{total_time:.1f}s 終い:{final_1f:.1f}s"

def parse_past_race_stats(order_str, passage_str, agari_str, past_tousuu=None, interval_str="", is_shinba=False):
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
    except:
        t_text = ""

    i_info = f"[{interval_str}] " if interval_str and str(interval_str) not in ['nan', 'NaN', ''] else ""
    return f"{i_info}着順:{order_str} ({t_text}通過:{pass_clean} / 上がり3F:{agari_str})"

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
    except:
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
    elif "☆" in mark:
        return "badge-ana"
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
    if "マ" in k:
        return "自在"
    return "不明"

@st.cache_data
def load_future_data():
    if os.path.exists(FUTURE_CSV):
        df_f = pd.read_csv(FUTURE_CSV, dtype={'race_id': str, '枠番': str, '馬番': str}, encoding='utf-8-sig')
        df_f['race_id'] = df_f['race_id'].astype(str).str.zfill(12)
        df_f['place_name'] = df_f['race_id'].str[4:6].map({"01":"札幌","02":"函館","03":"福島","04":"新潟","05":"東京","06":"中山","07":"中京","08":"京都","09":"阪神","10":"小倉"}).fillna("開催場")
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
    df = df.sort_values(by=['win_prob'], ascending=False).reset_index(drop=True)

    mark_list = ['◎', '◯', '▲', '△', '☆']
    df['初期印'] = [mark_list[i] if i < len(mark_list) else '消' for i in range(len(df))]

    try:
        race_day = int(target_key[8:10])
    except:
        race_day = 1

    return df, race_day

def generate_base_table(disp_df, is_shinba=False):
    html = "<div class='table-container'><table class='kachi-table'>"
    init_prob_header = "Python参考値" if is_shinba else "Pythonベース勝率"
    init_mark_header = "初期印"
    html += f"<tr><th>枠番</th><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>オッズ</th><th>斤量</th><th>騎手</th><th>{init_prob_header}</th><th>{init_mark_header}</th></tr>"
    for _, r in disp_df.iterrows():
        w_num = str(r.get('枠番', ''))
        display_waku = w_num if w_num and w_num != 'nan' and not w_num.startswith("90") else "-"
        m_num = str(r['馬番'])
        display_umaban = "未定" if m_num.startswith("90") or int(float(m_num)) >= 90 else f"{int(float(m_num)):02d}"
        win_val = float(r.get('win_prob', 0)) * 100
        kinryo_val = float(r.get('斤量', 55.0))
        mark = r.get('初期印', '消')
        
        ninki_disp = f"{int(float(r['人気']))}人気" if pd.notna(r.get('人気')) else "-"
        odds_disp = f"{float(r['オッズ']):.1f}" if pd.notna(r.get('オッズ')) else "-"
        
        prob_disp = f"<span style='color:#7f8c8d;'>({win_val:.1f}%)</span>" if is_shinba else f"<b>{win_val:.1f}%</b>"
        mark_disp = f"<span class='badge-mark badge-keshi'>-</span>" if is_shinba else f"<span class='badge-mark {get_badge_class(mark)}'>{mark}</span>"

        html += f"<tr><td><b>{display_waku}</b></td><td><b>{display_umaban}</b></td><td style='text-align:left; font-weight:bold;'>{r.get('馬名', '-')}</td>"
        html += f"<td>{ninki_disp}</td><td>{odds_disp}</td><td>{kinryo_val:.1f}kg</td><td>{r.get('騎手', '-')}</td><td>{prob_disp}</td>"
        html += f"<td>{mark_disp}</td></tr>"
    html += "</table></div>"
    return html

def generate_fusion_multiplied_table(merged_df, is_shinba=False):
    html = "<div class='table-container'><table class='kachi-table'>"
    if is_shinba:
        html += "<tr><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>Gemini評価値</th><th>最終印</th><th style='text-align:left; min-width: 420px;'>Gemini単独評価根拠 (調教・血統・馬場適性)</th></tr>"
    else:
        html += "<tr><th>初期印</th><th>馬番</th><th style='text-align:left;'>馬名</th><th>人気</th><th>元勝率</th><th>Gemini倍率 / ボーナス</th><th>最終勝率 (補正後)</th><th>最終印</th><th style='text-align:left; min-width: 380px;'>補正理由 (物理・定性根拠)</th></tr>"
        
    for _, r in merged_df.iterrows():
        m_num = str(r.get('馬番', ''))
        display_umaban = "未定" if m_num.startswith("90") or int(float(m_num)) >= 90 else f"{int(float(m_num)):02d}"
        
        f_mark = r.get('最終印', '消')
        b_mark = r.get('初期印', '消')
        w_base = float(r.get('win_prob', 0)) * 100
        w_final = float(r.get('final_prob', 0)) * 100
        mult = float(r.get('補正係数', 1.0))
        bonus = float(r.get('bonus_pct', 0.0))
        
        ninki_val = int(float(r['人気'])) if pd.notna(r.get('人気')) else 99
        odds_val = float(r['オッズ']) if pd.notna(r.get('オッズ')) else 99.9
        ninki_disp = f"{ninki_val}人気 ({odds_val:.1f}倍)" if ninki_val != 99 else "-"
        
        if is_shinba:
            if mult >= 1.15:
                mult_str = f"<span class='multiplier-up'>★ {mult:.2f}</span>"
            elif mult <= 0.85:
                mult_str = f"<span class='multiplier-down'>▼ {mult:.2f}</span>"
            else:
                mult_str = f"<span class='multiplier-flat'>- {mult:.2f}</span>"
        else:
            if b_mark == '消':
                if bonus > 0:
                    mult_str = f"<span class='multiplier-up' style='color:#e67e22;'>ボーナス +{bonus:.1f}%</span> (評価 ×{mult:.2f})"
                else:
                    mult_str = f"<span class='multiplier-flat'>- (評価 ×{mult:.2f})</span>"
            else:
                if mult >= 1.15:
                    mult_str = f"<span class='multiplier-up'>乗算 ×{mult:.2f} ⬆</span>"
                elif mult <= 0.85:
                    mult_str = f"<span class='multiplier-down'>乗算 ×{mult:.2f} ⬇</span>"
                else:
                    mult_str = f"<span class='multiplier-flat'>乗算 ×{mult:.2f}</span>"
            
        tanpyo = r.get('短評', '-')
            
        if is_shinba:
            html += f"<tr><td><b>{display_umaban}</b></td><td style='text-align:left; font-weight:bold;'>{r.get('馬名', '-')}</td>"
            html += f"<td>{ninki_disp}</td><td>{mult_str}</td>"
            html += f"<td><span class='badge-mark {get_badge_class(f_mark)}'>{f_mark}</span></td>"
            html += f"<td style='text-align:left; font-size:14px; white-space:normal; line-height:1.5; padding: 10px; color:#2c3e50;'>{tanpyo}</td></tr>"
        else:
            html += f"<tr><td><span class='badge-mark {get_badge_class(b_mark)}'>{b_mark}</span></td>"
            html += f"<td><b>{display_umaban}</b></td><td style='text-align:left; font-weight:bold;'>{r.get('馬名', '-')}</td>"
            html += f"<td>{ninki_disp}</td>"
            html += f"<td>{w_base:.1f}%</td><td>{mult_str}</td><td><b style='color:#e74c3c; font-size:17px;'>{w_final:.1f}%</b></td>"
            html += f"<td><span class='badge-mark {get_badge_class(f_mark)}'>{f_mark}</span></td>"
            html += f"<td style='text-align:left; font-size:14px; white-space:normal; line-height:1.5; padding: 10px; color:#2c3e50;'>{tanpyo}</td></tr>"
            
    html += "</table></div>"
    return html

def clear_all_caches():
    st.cache_data.clear()

# ==========================================
# 🎯 画面表示
# ==========================================
st.sidebar.button("🔄 画面リロード", on_click=clear_all_caches, use_container_width=True)

col_logo, col_main = st.columns([1, 4])
if os.path.exists("logo.png"):
    with col_logo:
        st.image("logo.png", use_container_width=True)

with col_main:
    st.markdown("<div class='section-header' style='margin-top: 0;'>🎯 レース選択</div>", unsafe_allow_html=True)
    if df_future.empty:
        st.warning("出馬表データがありません。")
        st.stop()

    dates = sorted(df_future['day_label'].unique())
    sel_date = st.radio("開催日", dates, horizontal=True, label_visibility="collapsed")
    day_df = df_future[df_future['day_label'] == sel_date]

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
                        r_id = r_df['race_id'].iloc[0]
                        r_name = str(r_df.get('race_name', pd.Series([''])).iloc[0]).strip()
                        if cols[k].button(f"{r}R {r_name}" if r_name and r_name != 'nan' else f"{r}R", key=f"btn_{r_id}", use_container_width=True):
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
        mode_badge_html = "<span class='shinba-badge'>🐴 新馬戦 (見送り推奨・参考評価)</span>"
        active_system_instruction = base_system_instruction + "\n" + shinba_addon
        mode_label = "新馬戦モード"
    elif is_age2:
        mode_badge_html = "<span class='age2-badge'>🌱 2歳戦モード (馬連4点・厚張り推奨)</span>"
        active_system_instruction = base_system_instruction + "\n" + age2_addon
        mode_label = "2歳戦モード"
    else:
        mode_badge_html = "<span class='old-badge'>🔥 3歳以上・古馬戦モード (大穴ボーナス・馬連4点)</span>"
        active_system_instruction = base_system_instruction + "\n" + old_horse_addon
        mode_label = "3歳以上・古馬戦モード"

    st.markdown(f"<h2>🚀 {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 {mode_badge_html} <span style='font-size:18px; color:#7f8c8d;'>({surface_info}{distance_info}m / 開催{race_day}日目)</span></h2>", unsafe_allow_html=True)
    
    if res_df is not None:
        if is_shinba:
            st.info("💡【新馬戦モード】過去走データが存在しないため見送り推奨です（調教・血統の参考評価のみ表示）。")
            st.markdown("<div class='section-header'>📊 1. 出走馬一覧（過去走データなし）</div>", unsafe_allow_html=True)
            st.markdown(generate_base_table(res_df, is_shinba=True), unsafe_allow_html=True)
        else:
            st.markdown("<div class='section-header'>📊 1. Pythonベース地力スコア（純正◎ロック対象）</div>", unsafe_allow_html=True)
            st.markdown(generate_base_table(res_df, is_shinba=False), unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)

        btn_label = f"⚡ Geminiによる相手選別・レバレッジ補正を実行（{mode_label}）"
        if st.button(btn_label, type="primary", use_container_width=True):
            if not GEMINI_API_KEY:
                st.error("【設定エラー】GEMINI_API_KEYが設定されていません。")
                st.stop()

            total_horses = len(res_df)

            weights = res_df['斤量'].astype(float)
            min_w = float(weights.min())
            max_w = float(weights.max())
            avg_w = float(weights.mean())
            has_weight_gap = (max_w - min_w) >= 0.5

            res_df['chokyo_summary'] = res_df['調教タイム'].apply(lambda x: parse_training_lap_stats(x, display_race_name))
            res_df['weight_info'] = [
                format_weight_analysis(float(r.get('斤量', 55.0)), min_w, max_w, avg_w, has_weight_gap, r.get('前走斤量'), r.get('前々走斤量'), r.get('前走着順', ''), is_shinba=is_shinba)
                for _, r in res_df.iterrows()
            ]

            table_summary = []
            for i, (_, r) in enumerate(res_df.iterrows()):
                m_str = str(r['馬番'])
                display_m = "未定" if m_str.startswith("90") else f"{int(float(m_str)):02d}"
                win_val = float(r.get('win_prob', 0)) * 100
                weight_info = r['weight_info']
                jockey_val = str(r.get('騎手', '-'))
                kyakushitsu_val = str(r.get('推測脚質', '-'))
                sire = str(r.get('父', '不明'))
                bms = str(r.get('母父', '不明'))
                blood_info = f"血統: 父[{sire}] 母父[{bms}]"
                chokyo_summary = r['chokyo_summary']
                
                past_summary = parse_past_race_stats(
                    order_str=r.get('前走着順', '-'),
                    passage_str=r.get('前走通過順', '-'),
                    agari_str=r.get('前走上がり3F', '-'),
                    past_tousuu=r.get('前走頭数', None),
                    interval_str=r.get('間隔', ''),
                    is_shinba=is_shinba
                )
                
                lock_note = "【システム固定本命◎】" if (not is_shinba and r.get('初期印') == '◎') else ""
                python_prob_str = "Python勝率:(新馬戦のため無効)" if is_shinba else f"Python勝率:{win_val:.1f}% {lock_note}"
                info = (f"馬番:{display_m} | 馬名:{r.get('馬名','')} | {python_prob_str} | {weight_info} | "
                        f"脚質:{kyakushitsu_val} | 騎手:{jockey_val} | {blood_info} | "
                        f"前走:{past_summary} | 調教分析:{chokyo_summary}")
                table_summary.append(info)

            prompt = f"""
以下の出走馬データに基づき、指示に従って全出走馬の補正係数と理由を出力してください。

【適用評価モード】: {mode_label}
【対象レース】: {r_info['place_name']} {r_info['r_num']}R 【{display_race_name}】 ({surface_info}{distance_info}m)
【出走頭数】: {total_horses}頭
【斤量条件】: {"【全頭同斤量（斤量差なし）】" if not has_weight_gap else f"【斤量差あり（ハンデ/別定）】最軽量:{min_w:.1f}kg 〜 最重量:{max_w:.1f}kg (最大格差:{max_w-min_w:.1f}kg)"}

【出走馬データ一覧】
{chr(10).join(table_summary)}
"""

            with st.spinner(f"🧠 Geminiが【{mode_label}】で相手馬と厳選ヒモ穴を精密鑑定中..."):
                client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})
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
                    
                    result = RaceCoefficientResult.model_validate_json(response.text)
                    coeff_df = pd.DataFrame([c.model_dump() for c in result.coefficients])
                    
                    if not coeff_df.empty and '馬名' in coeff_df.columns:
                        coeff_df['馬名_clean'] = coeff_df['馬名'].astype(str).apply(clean_name)
                        coeff_df_clean = coeff_df[['馬名_clean', '補正係数', '短評']].dropna(subset=['馬名_clean'])
                        
                        merged = pd.merge(res_df, coeff_df_clean, on='馬名_clean', how='left')
                        merged['補正係数'] = merged['補正係数'].fillna(1.0)
                        merged['短評'] = merged['短評'].fillna('データ保留')
                        
                        clipped_coeffs = []
                        for _, r in merged.iterrows():
                            mult = float(r.get('補正係数', 1.0))
                            c_tag = str(r.get('chokyo_summary', ''))
                            if not is_shinba:
                                if mult < 0.65:
                                    mult = 0.65
                                if mult > 1.45:
                                    mult = 1.45
                            if "減速" in c_tag and mult > 1.00:
                                mult = 1.00
                            clipped_coeffs.append(mult)
                        merged['補正係数'] = clipped_coeffs

                        # ==========================================
                        # 💥 ハイブリッド勝率計算（印内は乗算、印外はボーナス加算）
                        # ==========================================
                        is_danger = False
                        if is_shinba:
                            merged['bonus_pct'] = 0.0
                            merged['raw_final'] = merged['補正係数']
                            merged['final_prob'] = merged['raw_final'] / merged['raw_final'].sum()
                            merged = merged.sort_values(by='final_prob', ascending=False).reset_index(drop=True)
                        else:
                            python_1st = merged[merged['初期印'] == '◎'].iloc[0]
                            is_danger = float(python_1st['補正係数']) <= 0.88
                            
                            raw_finals = []
                            bonuses = []
                            
                            for _, r in merged.iterrows():
                                base_p = float(r['win_prob'])
                                mult = float(r['補正係数'])
                                mark = r['初期印']
                                
                                if mark != '消':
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
                            
                            if is_danger:
                                merged = merged.sort_values(by='final_prob', ascending=False).reset_index(drop=True)
                            else:
                                honmei_df = merged[merged['初期印'] == '◎'].copy()
                                others_df = merged[merged['初期印'] != '◎'].sort_values(by='final_prob', ascending=False).copy()
                                merged = pd.concat([honmei_df, others_df], ignore_index=True)
                        
                        # 🎯 最終印の決定
                        marks = ['◎', '◯', '▲', '△', '☆']
                        final_marks = ['消'] * len(merged)

                        for idx in range(min(len(marks), len(merged))):
                            final_marks[idx] = marks[idx]

                        if not is_shinba and not is_age2:
                            chuu_candidates = []
                            for idx in range(len(marks), len(merged)):
                                row_m = merged.iloc[idx]
                                mult = float(row_m.get('補正係数', 1.0))
                                c_tag = str(row_m.get('chokyo_summary', ''))
                                if ("極限加速" in c_tag) and (mult >= 1.20):
                                    chuu_candidates.append((idx, mult))
                            chuu_candidates.sort(key=lambda x: -x[1])
                            if chuu_candidates:
                                final_marks[chuu_candidates[0][0]] = '注'

                        merged['最終印'] = final_marks
                        
                        st.markdown(f"""
                        <div class='gemini-view-card'>
                            <div class='gemini-view-title'>📝 トラックマンGeminiのレース物理バイアス統括 ({mode_label})</div>
                            <p class='gemini-view-text'>{result.summary}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # ==========================================
                        # 🎟 最終買い目判定（馬連4点・傾斜厚張り1,000円）
                        # ==========================================
                        def get_fmt_u(idx):
                            if idx >= len(merged):
                                return "-"
                            u_str = str(merged.iloc[idx].get('馬番', ''))
                            return f"{int(float(u_str)):02d}" if u_str and not u_str.startswith('90') else "-"

                        u_honmei = get_fmt_u(0)
                        u_taikou = get_fmt_u(1)
                        u_tanana = get_fmt_u(2)
                        u_renka1 = get_fmt_u(3)
                        u_renka2 = get_fmt_u(4)
                        
                        lock_status = "⚠️【危険検知・ロック解除】◎2番手譲渡" if (not is_shinba and is_danger) else "🔒【強軸◎固定】"

                        chuu_horses = merged[merged['最終印'] == '注']
                        chuu_html = ""
                        if not chuu_horses.empty:
                            ch = chuu_horses.iloc[0]
                            m_str = str(ch.get('馬番', ''))
                            umaban = f"{int(float(m_str)):02d}" if m_str and not m_str.startswith('90') else "-"
                            chuu_html = f"""
                            <div style='margin-top: 12px; padding: 10px 14px; background-color: #fff9e6; border-left: 4px solid #f39c12; border-radius: 4px;'>
                                <div style='font-weight: bold; color: #d35400; font-size: 15px;'>🔥【厳選ヒモ穴（注）警戒】※買い目には含めず参考表示のみ</div>
                                <div style='font-size: 14px; color: #444; margin-top: 4px; line-height: 1.6;'>
                                    <b>🥇【馬番{umaban} {ch['馬名']}】</b>(評価 ×{ch['補正係数']:.2f} / ボーナス +{ch['bonus_pct']:.1f}%) : {ch.get('短評', '-')}
                                </div>
                            </div>"""

                        st.markdown("<div class='sense-card'>", unsafe_allow_html=True)
                        st.markdown("<div class='sense-title'>🎟 推奨買い目：馬連1頭軸 4点傾斜厚張り（1レース 1,000円配分）</div>", unsafe_allow_html=True)
                        
                        if is_shinba:
                            st.markdown("""
                            <div style='font-size: 15px; color: #d35400; font-weight: bold;'>
                                ⚠️ 新馬戦は過去走データがないため【原則見送り（ケン）推奨】です。
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div style='font-size: 16px; color: #2c3e50; line-height: 1.8;'>
                                🎯 <b>馬連 流し（計4点 ＝ 1,000円）</b><br>
                                ➔ <b>◎{u_honmei} － ◯{u_taikou}</b> ： <b>300円</b>（大本線）<br>
                                ➔ <b>◎{u_honmei} － ▲{u_tanana}</b> ： <b>300円</b>（本線）<br>
                                ➔ <b>◎{u_honmei} － △{u_renka1}</b> ： <b>200円</b>（中穴ボーナス圏）<br>
                                ➔ <b>◎{u_honmei} － ☆{u_renka2}</b> ： <b>200円</b>（大穴ボーナス圏）
                            </div>
                            <div style='font-size: 14px; color: #7f8c8d; margin-top: 8px;'>
                                ※勝率ボーナスで引き上げた伏兵（△・☆）まで馬連で網羅する高回収率フォーメーションです。<br>
                                ※軸状態: {lock_status}
                            </div>
                            {chuu_html}
                            """, unsafe_allow_html=True)

                        st.markdown("</div>", unsafe_allow_html=True)
                        
                        section2_header = "🔥 2. Gemini単独評価結果（調教ラップ×血統適性ソート）" if is_shinba else f"🔥 2. 数学融合結果（{lock_status} × 相手Gemini選別 / {mode_label}）"
                        st.markdown(f"<div class='section-header'>{section2_header}</div>", unsafe_allow_html=True)
                        st.markdown(generate_fusion_multiplied_table(merged, is_shinba=is_shinba), unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"❌ API通信・計算エラー: {e}")