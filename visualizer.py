import cv2
import numpy as np


STAFF_COLOR = (255, 100, 0)  # スタッフ：明るい青色 (B, G, R)
VISITOR_COLOR = (0, 0, 255)  # 来場者：赤
LOST_COLOR = (0, 165, 255)   # 忘れ物の可能性：オレンジ
UNKNOWN_COLOR = (0, 200, 0)  # 所持者不明（起動時から置いてあるカバン）：緑（オレンジは忘れ物の可能性で使うため）


def _owner_color(real_id):
    return STAFF_COLOR if str(real_id).startswith("S") else VISITOR_COLOR


def _dashed_rect(img, p0, p1, color, thickness=1, dash=8):
    """点線の枠（OpenCV には点線の描画が無いので線分を並べる）"""
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, dash * 2):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), color, thickness)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), color, thickness)
    for y in range(y0, y1, dash * 2):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), color, thickness)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), color, thickness)


class Visualizer:
    def draw(self, img, booths, tracks, bags=()):
        output = img.copy()

        # ブースの枠線を描画
        for booth_name, pts in booths.items():
            cv2.polylines(output, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
            text_x, text_y = pts[0][0], pts[0][1]
            cv2.putText(output, booth_name, (text_x + 5, text_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        for track in tracks:
            x0, y0, x1, y1 = track["box"]
            current_booth = track.get("current_booth")
            dwell_time = track.get("dwell_time", 0.0)
            label = track.get("label", f"ID:{track['track_id']}")
            status = track.get("real_status", "")
            trajectory_points = track.get("trajectory_points", [])
            
            # 🟢 Sで始まるか（スタッフか）判定するために real_id を取得
            real_id = track.get("real_id", "")

            # 🟢 色と太さの決定ロジック
            color = _owner_color(real_id)
            thickness = 3 if real_id.startswith("S") else 2  # スタッフは枠線を太くして目立たせる

            # 軌跡（歩いたルート）の描画
            if len(trajectory_points) >= 2:
                points = np.array(trajectory_points, dtype=np.int32).reshape(-1, 1, 2)
                # 軌跡の色も同じように合わせる
                cv2.polylines(output, [points], isClosed=False, color=color, thickness=2)

            # テキストラベルの生成
            text = label
            # if status:
            #     text += f" {status}"
            if current_booth and not real_id.startswith("S"):
                text += f" {dwell_time:.1f}sec"
            if track.get("items"):
                text += f" [{', '.join(track['items'])}]"

            # 枠と文字の描画
            cv2.rectangle(output, (x0, y0), (x1, y1), color, thickness)
            cv2.putText(output, text, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness)

        self._draw_bags(output, bags)
        return output

    @staticmethod
    def _draw_bags(output, bags):
        """bag_tracker が返したカバンを描く（cv2.putText は日本語を描けないので英字で表示する）"""
        for bag in bags:
            x0, y0, x1, y1 = bag["box"]
            if bag["style"] == "lost":
                cv2.rectangle(output, (x0, y0), (x1, y1), LOST_COLOR, 4)
                cv2.putText(output, f"LOST? {bag['label']} {bag['minutes']}min", (x0, max(15, y0 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, LOST_COLOR, 2)
                continue
            if bag["style"] == "unknown":
                cv2.rectangle(output, (x0, y0), (x1, y1), UNKNOWN_COLOR, 2)
                cv2.putText(output, bag["label"], (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, UNKNOWN_COLOR, 2)
                continue
            color = _owner_color(bag["owner"])
            if bag["style"] == "dashed":
                _dashed_rect(output, (x0, y0), (x1, y1), color, 1)
            else:
                cv2.rectangle(output, (x0, y0), (x1, y1), color, 1)
            cv2.putText(output, bag["label"], (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)