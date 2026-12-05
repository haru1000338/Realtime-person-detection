import streamlit as st
import pandas as pd
import plotly.express as px
import time
import os

DWELL_LOG = "dwell_log.csv"    # 人がエリアを出たときの記録（logger.py が書く）
BAG_LOG = "bag_events.csv"     # カバンの出来事の記録（bag_tracker.py が書く）

# 列名は CSV の1行目（ヘッダー）から読む。ここにあるのは表示名を付ける列だけで、
# 新しい列が CSV に増えたときもそのまま生ログの表に出る
DWELL_COLUMNS = ["Timestamp", "Area_name", "Track_ID", "Real_ID", "Status", "ReID_Score", "Dwell_Time_sec", "Items"]

STATUS_JA = {"new_visitor": "新規", "matched_visitor": "再来（照合）", "staff": "スタッフ"}
ITEM_JA = {"backpack": "リュック", "handbag": "ハンドバッグ"}
BAG_EVENT_JA = {
    "locked": "持ち主が決定",
    "owner_changed": "持ち主を変更",
    "owner_absent": "持ち主が見えなくなった",
    "owner_returned": "持ち主が戻った",
    "lost_suspected": "忘れ物の可能性",
    "gone": "カバンが見えなくなった",
    "reacquired": "カバンを再発見",
    "reacquire_ambiguous": "再発見（候補が複数）",
    "unassigned": "持ち主不明のまま消えた",
    "background": "起動時から置いてあるカバン",
}

# ページの設定
st.set_page_config(page_title="来場者動線分析", layout="wide", initial_sidebar_state="expanded")
st.title("📊 滞在分析ダッシュボード")


def area_name(name):
    """ログ上の名前（Area_A）を画面用の名前（エリアA）にする。旧形式の Booth_A も同じに扱う"""
    if isinstance(name, str):
        for prefix in ("Area_", "Booth_"):
            if name.startswith(prefix):
                return "エリア" + name[len(prefix):]
    return name


def items_ja(value):
    """"backpack?;handbag" → "リュック（仮）、ハンドバッグ"。? は持ち主が仮決めのもの"""
    if not isinstance(value, str) or not value:
        return ""
    out = []
    for item in value.split(";"):
        provisional = item.endswith("?")
        name = ITEM_JA.get(item.rstrip("?"), item.rstrip("?"))
        out.append(name + ("（仮）" if provisional else ""))
    return "、".join(out)


def file_mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


# 引数の mtime（ファイルの更新時刻）がキャッシュの鍵に入る → 書き込まれたら次の更新ですぐ読み直す
@st.cache_data
def load_dwell(filepath, mtime):
    if not os.path.exists(filepath):
        return pd.DataFrame()
    try:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    except Exception:
        return pd.DataFrame()
    # ヘッダーの無い古いファイルは、1行目がデータとして読まれているので列名を付け直す
    if "Timestamp" not in df.columns:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False, header=None)
        df.columns = DWELL_COLUMNS[:len(df.columns)] + [f"列{i}" for i in range(len(DWELL_COLUMNS), len(df.columns))]
    # 旧形式（列名 Booth_name）のファイルも読めるようにする
    df = df.rename(columns={"Booth_name": "Area_name"})
    for col in DWELL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    if df.empty:
        return df

    df["Dwell_Time_sec"] = pd.to_numeric(df["Dwell_Time_sec"], errors="coerce").fillna(0.0)
    df["ReID_Score"] = pd.to_numeric(df["ReID_Score"], errors="coerce").fillna(0.0)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    # 判定待ち（waiting）の行は ID が仮なので集計に入れない
    df = df[df["Status"] != "waiting"]
    df["エリア"] = df["Area_name"].map(area_name)
    return df


@st.cache_data
def load_bags(filepath, mtime):
    if not os.path.exists(filepath):
        return pd.DataFrame()
    try:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    except Exception:
        return pd.DataFrame()
    if df.empty or "Timestamp" not in df.columns:
        return pd.DataFrame()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    df["出来事"] = df["Event"].map(lambda e: BAG_EVENT_JA.get(e, e))
    df["種類"] = df["Class"].map(lambda c: ITEM_JA.get(c, c))
    return df


df = load_dwell(DWELL_LOG, file_mtime(DWELL_LOG))
bags = load_bags(BAG_LOG, file_mtime(BAG_LOG))

# 🌟 サイドバー：フィルター
st.sidebar.header("🔍 フィルター設定")
target = st.sidebar.radio("分析対象を選択", ["来場者のみ", "全員（スタッフ含む）", "スタッフのみ"])

# 最新の記録時刻（ログが今も書かれているかの目安）
latest = [d["Timestamp"].max() for d in (df, bags) if not d.empty]
if latest:
    st.caption(f"🕒 最新の記録: {max(latest):%Y-%m-%d %H:%M:%S}　（画面の更新: {pd.Timestamp.now():%H:%M:%S}）")

tab_area, tab_bag, tab_raw = st.tabs(["🗺️ エリア別の滞在", "👜 持ち物・忘れ物", "📝 最新の記録"])

if df.empty:
    filtered_df = df
else:
    if target == "来場者のみ":
        filtered_df = df[df["Status"] != "staff"]
    elif target == "スタッフのみ":
        filtered_df = df[df["Status"] == "staff"]
    else:
        filtered_df = df

# ==========================================
# タブ1: エリア別の滞在
# ==========================================
with tab_area:
    if df.empty:
        st.warning(f"滞在の記録（{DWELL_LOG}）が見つかりません。カメラシステムを起動して記録を作ってください。")
    elif filtered_df.empty:
        st.info("選択された条件に一致するデータが現在ありません。")
    else:
        col1, col2, col3 = st.columns(3)
        count_label = "来場者数" if target == "来場者のみ" else "ユニーク人数"
        col1.metric(count_label, f"{filtered_df['Real_ID'].nunique()} 人")
        # 人（Real_ID）ごとに合計滞在時間を出し、その平均を取る
        avg_per_person = filtered_df.groupby("Real_ID")["Dwell_Time_sec"].sum().mean()
        col2.metric("1人あたりの平均滞在時間", f"{avg_per_person:.1f} 秒")
        with_items = filtered_df.loc[filtered_df["Items"] != "", "Real_ID"].nunique()
        col3.metric("カバンを持っていた人", f"{with_items} 人")

        st.markdown("---")
        st.subheader(f"🗺️ エリア別分析（対象: {target}）")
        chart_col1, chart_col2 = st.columns(2)

        # エリアごとの訪問者数（そのエリアに来たユニークな人数）と、1回の滞在あたりの平均・最大
        area_visitors = filtered_df.groupby("エリア")["Real_ID"].nunique().reset_index(name="訪問者数")
        area_times = filtered_df.groupby("エリア").agg(
            平均滞在時間_秒=("Dwell_Time_sec", "mean"),
            最大滞在時間_秒=("Dwell_Time_sec", "max"),
        ).reset_index()
        area_stats = pd.merge(area_visitors, area_times, on="エリア")

        with chart_col1:
            fig_bar = px.bar(
                area_stats, x="エリア", y="訪問者数",
                color="エリア", text_auto=True,
                title="エリア別 訪問者数",
                labels={"訪問者数": "訪問者数 (人)", "エリア": "エリア名"},
            )
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, width="stretch")

        with chart_col2:
            st.markdown("**📊 エリア別 滞在時間データ (1回の滞在あたり)**")
            area_stats["平均滞在時間_秒"] = area_stats["平均滞在時間_秒"].round(1)
            area_stats["最大滞在時間_秒"] = area_stats["最大滞在時間_秒"].round(1)
            st.dataframe(area_stats.rename(columns={"エリア": "エリア名"}), width="stretch", hide_index=True)

# ==========================================
# タブ2: 持ち物・忘れ物
# ==========================================
with tab_bag:
    if bags.empty:
        st.info(f"カバンの記録（{BAG_LOG}）はまだありません。")
    else:
        # カバンごとの最後の出来事で、今の状態を判断する
        owned = bags[bags["Bag_ID"] != ""]
        last = owned.sort_values("Timestamp").groupby("Bag_ID").tail(1)
        lost_now = last[last["Event"] == "lost_suspected"]

        col1, col2, col3 = st.columns(3)
        col1.metric("持ち主が決まったカバン", f"{owned['Bag_ID'].nunique()} 個")
        col2.metric("忘れ物の可能性（現在）", f"{len(lost_now)} 個")
        col3.metric("持ち主不明のまま消えたカバン", f"{(bags['Event'] == 'unassigned').sum()} 件")

        if not lost_now.empty:
            st.error("👜 忘れ物の可能性があるカバン")
            st.dataframe(
                lost_now[["Timestamp", "Real_ID", "種類", "Bag_ID"]].rename(
                    columns={"Timestamp": "検知時刻", "Real_ID": "持ち主", "Bag_ID": "カバンID"}),
                width="stretch", hide_index=True,
            )

        st.markdown("**出来事の件数**")
        counts = bags["出来事"].value_counts().reset_index()
        counts.columns = ["出来事", "件数"]
        st.dataframe(counts, width="stretch", hide_index=True)

        st.markdown("**カバンの記録（新しい順・最新30件）**")
        shown = bags.sort_values("Timestamp", ascending=False).head(30)
        cols = ["Timestamp", "出来事", "Real_ID", "種類", "Bag_ID", "Score", "Detail"]
        cols += [c for c in shown.columns if c not in cols + ["Event", "Class", "Box"]]  # 新しく増えた列
        st.dataframe(
            shown[cols].rename(columns={"Timestamp": "時刻", "Real_ID": "持ち主", "Bag_ID": "カバンID",
                                        "Score": "スコア", "Detail": "詳細"}),
            width="stretch", hide_index=True,
        )

# ==========================================
# タブ3: 最新の記録（滞在ログ）
# ==========================================
with tab_raw:
    if filtered_df.empty:
        st.info("表示できる滞在の記録がありません。")
    else:
        st.subheader("📝 最新の滞在ログ（新しい順・判定待ちを除く）")
        n_rows = st.slider("表示する件数", 10, 200, 30, step=10)
        display_df = filtered_df.sort_values("Timestamp", ascending=False).head(n_rows).copy()
        display_df["Status"] = display_df["Status"].map(lambda s: STATUS_JA.get(s, s))
        display_df["Items"] = display_df["Items"].map(items_ja)
        # エリアは表示名の列を使い、元の Area_name は出さない。CSV に新しい列が増えたら後ろに並ぶ
        cols = ["Timestamp", "エリア"] + [c for c in display_df.columns if c not in ("Timestamp", "エリア", "Area_name")]
        st.dataframe(
            display_df[cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Timestamp": st.column_config.DatetimeColumn("時刻", format="YYYY-MM-DD HH:mm:ss"),
                "Track_ID": st.column_config.TextColumn("トラックID"),
                "Real_ID": st.column_config.TextColumn("人物ID"),
                "Status": st.column_config.TextColumn("判定"),
                "ReID_Score": st.column_config.NumberColumn("AI類似度", format="%.2f"),
                "Dwell_Time_sec": st.column_config.NumberColumn("滞在時間(秒)", format="%.1f"),
                "Items": st.column_config.TextColumn("持ち物"),
            },
        )

# 🔄 更新
st.sidebar.markdown("---")
if st.sidebar.button("🔄 手動で最新に更新"):
    st.rerun()
auto_refresh = st.sidebar.checkbox("自動更新（2秒ごと）", value=True)
if auto_refresh:
    time.sleep(2)
    st.rerun()
