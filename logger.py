import csv
import os
import shutil
from datetime import datetime

class DataLogger:
    def __init__(self, filepath="dwell_log.csv"):
        self.filepath = filepath
        self._migrate_booth_to_area()
        
        # ファイルが存在しない場合（初回起動時）は、新仕様のヘッダーを作成する
        if not os.path.exists(self.filepath):
            with open(self.filepath, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # 🌟 NEW: 記録する項目を大幅に拡張
                writer.writerow(["Timestamp", "Area_name", "Track_ID", "Real_ID", "Status", "ReID_Score", "Dwell_Time_sec", "Items"])
            print(f"📝 新規ログファイルを作成しました（拡張仕様）: {self.filepath}")

    def _migrate_booth_to_area(self):
        """旧形式（列名 Booth_name、値 Booth_A など）のログを、エリア表記（Area_name、Area_A）に書き換える

        書き換える前の内容は <ファイル名>.booth_backup.csv に残す。起動時に1回だけ動き、
        すでにエリア表記なら何もしない
        """
        if not os.path.exists(self.filepath):
            return
        with open(self.filepath, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        if not rows or "Booth_name" not in rows[0]:
            return
        col = rows[0].index("Booth_name")
        backup = os.path.splitext(self.filepath)[0] + ".booth_backup.csv"
        shutil.copyfile(self.filepath, backup)
        rows[0][col] = "Area_name"
        for row in rows[1:]:
            if len(row) > col and row[col].startswith("Booth_"):
                row[col] = "Area_" + row[col][len("Booth_"):]
        with open(self.filepath, mode='w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(rows)
        print(f"📝 ログをエリア表記に変換しました: {self.filepath}（変換前は {backup}）")

    # 🌟 NEW: 引数に real_id, status, reid_score を追加（エラー防止のため初期値を設定）
    def record_exit(self, track_id, dwell_time, area_name, real_id="Unknown", status="Unknown", reid_score=0.0, items=""):
        """
        人がエリアから出た瞬間に呼び出され、詳細なAIデータをCSVに1行追記する関数
        """
        # 1秒未満の滞在（ただ通り過ぎただけのノイズなど）は記録しない
        if dwell_time < 1.0:
            return

        # 現在の日時を取得 (例: 2026-05-31 14:30:15)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # スコアの表記ゆれを防ぐ（float型以外が来ても0.00にする）
        try:
            formatted_score = f"{float(reid_score):.2f}"
        except (ValueError, TypeError):
            formatted_score = "0.00"

        # CSVファイルに追記モード('a')で書き込む
        with open(self.filepath, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, area_name, track_id, real_id, status, formatted_score, f"{dwell_time:.1f}", items])
        
        # ターミナル表示をアップグレード（分析結果も同時出力！）
        print(f"💾 [LOG] {area_name}退場 | Track:{track_id} -> Real:{real_id} ({status}) | 類似度:{formatted_score} | 滞在:{dwell_time:.1f}秒")