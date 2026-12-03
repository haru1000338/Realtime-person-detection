import cv2
import numpy as np


STAFF_COLOR = (255, 100, 0)  # スタッフ：明るい青色 (B, G, R)
VISITOR_COLOR = (0, 0, 255)  # 来場者：赤
LOST_COLOR = (0, 165, 255)   # 忘れ物の可能性：オレンジ
UNKNOWN_COLOR = (0, 200, 0)  # 所持者不明（起動時から置いてあるカバン）：緑（オレンジは忘れ物の可能性で使うため）
PENDING_COLOR = (255, 255, 255)  # 持ち主がまだ決まっていないカバン：白
BOOTH_COLOR = (255, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_PAD = 2               # 文字の領域に足す余白（px）
LABEL_GAP = 4               # 枠と文字の間隔（px）
LABEL_FORGET_FRAMES = 30    # この間映らなかったラベルの位置は忘れる

# 置く順番（小さいほど先に置き、後から置くものが避ける）
PRIORITY_LOST, PRIORITY_PERSON, PRIORITY_BAG, PRIORITY_UNKNOWN, PRIORITY_PENDING = 0, 1, 2, 3, 4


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


def _overlap(a, b):
    """2 つの四角 (x0, y0, x1, y1) が重なる面積"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def _overlap_costs(cands, placed):
    """各候補が、置いてある文字の領域と重なる面積の合計（numpy でまとめて計算する）"""
    if len(placed) == 0:
        return np.zeros(len(cands))
    c = np.asarray(cands, dtype=np.float32)[:, None, :]
    p = np.asarray(placed, dtype=np.float32)[None, :, :]
    w = np.clip(np.minimum(c[..., 2], p[..., 2]) - np.maximum(c[..., 0], p[..., 0]), 0, None)
    h = np.clip(np.minimum(c[..., 3], p[..., 3]) - np.maximum(c[..., 1], p[..., 1]), 0, None)
    return (w * h).sum(axis=1)


_text_size_cache = {}


def _text_size(text, scale, thickness):
    """cv2.getTextSize の結果を覚えておく（同じ文字列は毎フレーム出てくるため）"""
    key = (text, scale, thickness)
    if key not in _text_size_cache:
        if len(_text_size_cache) > 2000:
            _text_size_cache.clear()
        _text_size_cache[key] = cv2.getTextSize(text, FONT, scale, thickness)
    return _text_size_cache[key]


def _candidates(box, tw, th, img_w, img_h):
    """枠の周りの 8 か所の候補（文字の領域の左上の座標）。画面の内側に寄せて返す

    tw, th は余白を含む文字の領域の幅と高さ
    """
    x0, y0, x1, y1 = box
    g = LABEL_GAP
    raw = [
        (x0, y0 - g - th),        # 0: 上・左寄せ（従来の位置）
        (x1 - tw, y0 - g - th),   # 1: 上・右寄せ
        (x0, y1 + g),             # 2: 下・左寄せ
        (x1 - tw, y1 + g),        # 3: 下・右寄せ
        (x0 - g - tw, y0),        # 4: 左外側・上寄せ
        (x1 + g, y0),             # 5: 右外側・上寄せ
        (x0 + g, y0 + g),         # 6: 内側・上
        (x0 + g, y1 - g - th),    # 7: 内側・下
    ]
    out = []
    for x, y in raw:
        x = int(min(max(x, 0), max(img_w - tw, 0)))
        y = int(min(max(y, 0), max(img_h - th, 0)))
        out.append((x, y, x + tw, y + th))
    return out


class LabelLayout:
    """文字同士が重ならないよう、ラベルを枠の周りに置く

    ちらつきを防ぐため、前のフレームで選んだ候補がまだ重ならなければそれを使い続ける。
    """

    def __init__(self):
        self.prev = {}   # { ラベルの名前: (候補の番号, 最後に置いたフレーム) }
        self.frame = 0

    def place(self, labels, fixed_rects, img_w, img_h):
        """labels: [{"key", "text", "box", "scale", "thickness", "priority"}]
        fixed_rects: すでに置いてある文字の領域（ブース名など）
        戻り値: [(label, 文字の領域 (x0, y0, x1, y1))]
        """
        self.frame += 1
        placed = list(fixed_rects)
        out = []
        # 同じ順位の中では名前で並べ、フレームごとに置く順番が入れ替わらないようにする
        for lab in sorted(labels, key=lambda l: (l["priority"], str(l["key"]))):
            (tw, th), base = _text_size(lab["text"], lab["scale"], lab["thickness"])
            w, h = tw + 2 * LABEL_PAD, th + base + 2 * LABEL_PAD
            cands = _candidates(lab["box"], w, h, img_w, img_h)

            prev = self.prev.get(lab["key"])
            # 多くのフレームでは前の位置がそのまま使えるので、先にそれだけを確かめる
            if prev is not None and not any(_overlap(cands[prev[0]], r) for r in placed):
                idx = prev[0]
            else:
                costs = _overlap_costs(cands, placed)
                idx = next((i for i, c in enumerate(costs) if c == 0), None)
                if idx is None:
                    idx = int(np.argmin(costs))
            self.prev[lab["key"]] = (idx, self.frame)
            placed.append(cands[idx])
            out.append((lab, cands[idx]))

        # 長く映っていないラベルの位置は忘れる
        for k in [k for k, (_, f) in self.prev.items() if self.frame - f > LABEL_FORGET_FRAMES]:
            del self.prev[k]
        return out


def _put_label(img, lab, rect):
    """文字の領域の中に文字を描く（putText の座標は文字のベースライン）"""
    (_, th), _ = _text_size(lab["text"], lab["scale"], lab["thickness"])
    org = (rect[0] + LABEL_PAD, rect[1] + LABEL_PAD + th)
    cv2.putText(img, lab["text"], org, FONT, lab["scale"], lab["color"], lab["thickness"])


class Visualizer:
    def __init__(self):
        self.layout = LabelLayout()

    def draw(self, img, booths, tracks, bags=()):
        output = img.copy()
        img_h, img_w = output.shape[:2]
        labels = []

        # ブースの枠線と名前（名前は位置が固定なので、ほかのラベルが避ける対象にする）
        booth_rects = []
        for booth_name, pts in booths.items():
            cv2.polylines(output, [pts], isClosed=True, color=BOOTH_COLOR, thickness=2)
            text_x, text_y = int(pts[0][0]) + 5, int(pts[0][1]) + 25
            cv2.putText(output, booth_name, (text_x, text_y), FONT, 0.7, BOOTH_COLOR, 2)
            (tw, th), base = cv2.getTextSize(booth_name, FONT, 0.7, 2)
            booth_rects.append((text_x - LABEL_PAD, text_y - th - LABEL_PAD, text_x + tw + LABEL_PAD, text_y + base + LABEL_PAD))

        for track in tracks:
            x0, y0, x1, y1 = track["box"]
            real_id = track.get("real_id", "")
            color = _owner_color(real_id)
            thickness = 3 if real_id.startswith("S") else 2  # スタッフは枠線を太くして目立たせる

            # 軌跡（歩いたルート）の描画
            trajectory_points = track.get("trajectory_points", [])
            if len(trajectory_points) >= 2:
                points = np.array(trajectory_points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(output, [points], isClosed=False, color=color, thickness=2)

            cv2.rectangle(output, (x0, y0), (x1, y1), color, thickness)
            # 画面には real_id だけを「ID」として出す（照合前は id_manager が "..." を渡す）。
            # track_id・滞在時間・持ち物は出さない（CSV とダッシュボードには残る。持ち物はカバンの枠に出る）
            labels.append({"key": f"track:{track['track_id']}", "text": f"ID:{track.get('label', '...')}",
                           "box": (x0, y0, x1, y1), "color": color, "scale": 0.7, "thickness": thickness,
                           "priority": PRIORITY_PERSON})

        labels.extend(self._draw_bags(output, bags))

        # 枠をすべて描いてから文字を描く（文字が枠の線で欠けないように）
        for lab, rect in self.layout.place(labels, booth_rects, img_w, img_h):
            _put_label(output, lab, rect)
        return output

    @staticmethod
    def _draw_bags(output, bags):
        """カバンの枠を描き、ラベルの情報を返す（cv2.putText は日本語を描けないので英字で表示する）"""
        labels = []
        for bag in bags:
            x0, y0, x1, y1 = bag["box"]
            key = f"bag:{bag.get('key', bag['label'])}"
            if bag["style"] == "lost":
                cv2.rectangle(output, (x0, y0), (x1, y1), LOST_COLOR, 4)
                labels.append({"key": key, "text": f"LOST? {bag['label']} {bag['minutes']}min", "box": bag["box"],
                               "color": LOST_COLOR, "scale": 0.7, "thickness": 2, "priority": PRIORITY_LOST})
                continue
            if bag["style"] == "pending":
                cv2.rectangle(output, (x0, y0), (x1, y1), PENDING_COLOR, 1)
                labels.append({"key": key, "text": bag["label"], "box": bag["box"],
                               "color": PENDING_COLOR, "scale": 0.5, "thickness": 1, "priority": PRIORITY_PENDING})
                continue
            if bag["style"] == "unknown":
                cv2.rectangle(output, (x0, y0), (x1, y1), UNKNOWN_COLOR, 2)
                labels.append({"key": key, "text": bag["label"], "box": bag["box"],
                               "color": UNKNOWN_COLOR, "scale": 0.6, "thickness": 2, "priority": PRIORITY_UNKNOWN})
                continue
            color = _owner_color(bag["owner"])
            if bag["style"] == "dashed":
                _dashed_rect(output, (x0, y0), (x1, y1), color, 1)
            else:
                cv2.rectangle(output, (x0, y0), (x1, y1), color, 1)
            labels.append({"key": key, "text": bag["label"], "box": bag["box"],
                           "color": color, "scale": 0.5, "thickness": 1, "priority": PRIORITY_BAG})
        return labels
