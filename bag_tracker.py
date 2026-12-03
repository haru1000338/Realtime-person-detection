"""カバンの検出結果を持ち主（real_id）に紐づけ、位置と忘れ物の可能性を管理する。

設計は docs/design/bag_detection.md を参照。
カバン自体は ByteTrack で追跡せず、ID も振らない。持ち主の real_id とクラスから決める。
"""
import csv
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import torch

# COCO のクラス ID と名前
BAG_CLASSES = {24: "backpack", 26: "handbag"}

# クラスごとに変える値（将来スマートフォン等を加えるときはここに1行足す）
CLASS_PARAMS = {
    24: {"conf": 0.3, "confirm_k": 3, "confirm_n": 5, "reacq_ratio": 0.6},
    26: {"conf": 0.3, "confirm_k": 3, "confirm_n": 5, "reacq_ratio": 0.6},
}

BG_SEC = 5.0               # 起動直後に背景を登録する期間
CONTAIN_TH = 0.5           # 包含率で候補とする下限
DIST_RATIO = 0.3           # 距離で候補とする上限（人物の枠の高さに対する比）
AMBIGUOUS_RANGE = (0.7, 1.4)  # 2人の距離の比がこの範囲なら、どちらにも投票しない
# 持ち主の決め方（設計書 §5.2）。人ごとに「一緒に動いた時間」と「近くにいた時間」を秒で数える
OWNER_MOVE_SEC = 2.0       # 持ち主にするのに必要な一緒に動いた時間
MOVE_WINDOW_SEC = 1.0      # 一緒に動いたかを判定する直近の時間
MOVE_STEP_RATIO = 0.1      # MOVE_WINDOW_SEC の間に動いたとみなす移動量の下限（人物の枠の高さに対する比）
REL_STD_MAX = 0.25         # 一緒に動いたとみなす相対位置のばらつきの上限
PROVISIONAL_NEAR_SEC = 10.0  # 仮の持ち主にするのに必要な近くにいた時間
PROVISIONAL_RATIO = 2.0    # 仮の持ち主の近くにいた時間が、2 番目の人の何倍以上必要か
OWNER_SWITCH_MARGIN_SEC = 2.0  # 持ち主を入れ替えるのに必要な一緒に動いた時間の差
DT_MAX = 0.5               # 1 フレームで足す時間の上限（通信の途切れで一度に大きく増えないように）
MATCH_IOU = 0.3            # with_owner の推定位置との IoU 下限
STATIC_IOU = 0.5           # 固定位置（最後に見えた位置・背景）との IoU 下限
TENTATIVE_IOU = 0.3        # 仮検出どうしを同じ物とみなす IoU 下限
CROSS_CLASS_IOU = 0.7      # クラスの違う検出を同じ物とみなす IoU 下限
FEAT_SIM_MIN = 0.5         # 特徴量の類似度の下限（暫定。測定後に決める）
FEAT_AMBIGUOUS = 0.05      # 再検出の候補の類似度の差がこれ未満なら保留する
FEAT_DIVERSITY = 0.95      # これ以上似ている特徴量はプールに足さない
MAX_FEATURES = 3           # 1つのカバンが持つ特徴量の最大数
EMA_ALPHA = 0.3            # 相対位置の更新の速さ
MAX_MISS = 30              # occluded の推定位置を描くフレーム数
UNOWNED_DROP_SEC = 5.0     # 持ち主の付かない検出を捨てるまでの時間（数えた時間も捨てる）
GAP_SEC = 60.0             # owner_absent で見失いを許す時間
LOST_SUSPECT_SEC = 1200.0  # 忘れ物の可能性とするまでの時間

CONFIRMED_STATUSES = ("new_visitor", "matched_visitor", "staff")


# ---------------------------------------------------------------- 幾何の補助関数

def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def containment(item, person):
    """カバンの枠のうち、人物の枠と重なる面積の割合"""
    ix0, iy0 = max(item[0], person[0]), max(item[1], person[1])
    ix1, iy1 = min(item[2], person[2]), min(item[3], person[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = (item[2] - item[0]) * (item[3] - item[1])
    return inter / area if area > 0 else 0.0


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def dist_to_box(pt, box):
    """点から枠の最も近い辺までの距離（枠の内側なら 0）"""
    dx = max(box[0] - pt[0], 0.0, pt[0] - box[2])
    dy = max(box[1] - pt[1], 0.0, pt[1] - box[3])
    return float(np.hypot(dx, dy))


def box_h(box):
    return max(1.0, box[3] - box[1])


def to_rel(item, person):
    """持ち主の枠に対する相対座標（枠の幅と高さで正規化。枠の外にはみ出す値も許す）"""
    w, h = max(1.0, person[2] - person[0]), box_h(person)
    return np.array([(item[0] - person[0]) / w, (item[1] - person[1]) / h,
                     (item[2] - person[0]) / w, (item[3] - person[1]) / h], dtype=np.float32)


def from_rel(rel, person):
    w, h = max(1.0, person[2] - person[0]), box_h(person)
    return (person[0] + rel[0] * w, person[1] + rel[1] * h, person[0] + rel[2] * w, person[1] + rel[3] * h)


def color_feature(img, box):
    """HSV の色ヒストグラム（H16×S8）。切り出しが小さすぎれば None"""
    if img is None:
        return None
    h, w = img.shape[:2]
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def feature_sim(feat, pool):
    """保存済みの特徴量との類似度の最大値（相関。-1〜1）。どちらかが無ければ None"""
    if feat is None or not pool:
        return None
    return max(float(cv2.compareHist(feat, f, cv2.HISTCMP_CORREL)) for f in pool)


# ---------------------------------------------------------------- 持ち主の時間

class OwnerClock:
    """カバン 1 つについて、人ごとの「一緒に動いた時間」と「近くにいた時間」を数える

    人の名前（pid）は照合が確定していれば real_id、照合待ちなら "t:<track_id>"
    """

    def __init__(self):
        self.move_sec = {}
        self.near_sec = {}
        self.samples = {}   # { pid: deque[(時刻, カバンの中心, 相対位置の中心, 人物の枠の高さ)] }

    def add(self, pid, now, dt, bag_box, person_box):
        """pid がこのフレームの持ち主の候補だったときに呼ぶ。一緒に動いたなら True"""
        self.near_sec[pid] = self.near_sec.get(pid, 0.0) + dt
        rel = to_rel(bag_box, person_box)
        q = self.samples.setdefault(pid, deque())
        q.append((now, center(bag_box), ((rel[0] + rel[2]) / 2, (rel[1] + rel[3]) / 2), box_h(person_box)))
        while q and now - q[0][0] > MOVE_WINDOW_SEC:
            q.popleft()
        if len(q) < 2:
            return False
        abs_c = np.array([x[1] for x in q])
        rel_c = np.array([x[2] for x in q])
        h = float(np.mean([x[3] for x in q]))
        moved = float(np.max(np.ptp(abs_c, axis=0))) >= MOVE_STEP_RATIO * h
        steady = float(np.max(np.std(rel_c, axis=0))) <= REL_STD_MAX
        if moved and steady:
            self.move_sec[pid] = self.move_sec.get(pid, 0.0) + dt
            return True
        return False

    def rename(self, old, new):
        for d in (self.move_sec, self.near_sec):
            if old in d:
                d[new] = d.get(new, 0.0) + d.pop(old)
        if old in self.samples:
            self.samples[new] = self.samples.pop(old)

    def best_move(self):
        """一緒に動いた時間が最も長い (pid, 秒)。誰もいなければ (None, 0)"""
        if not self.move_sec:
            return None, 0.0
        pid = max(self.move_sec, key=self.move_sec.get)
        return pid, self.move_sec[pid]

    def provisional(self):
        """仮の持ち主にできる pid（条件を満たさなければ None）"""
        ranked = sorted(self.near_sec.items(), key=lambda kv: -kv[1])
        if not ranked or ranked[0][1] < PROVISIONAL_NEAR_SEC:
            return None
        second = ranked[1][1] if len(ranked) >= 2 else 0.0
        return ranked[0][0] if ranked[0][1] >= PROVISIONAL_RATIO * second else None

    def to_dict(self):
        return {"move_sec": dict(self.move_sec), "near_sec": dict(self.near_sec)}

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.move_sec = dict(d.get("move_sec", {}))
        c.near_sec = dict(d.get("near_sec", {}))
        return c


# ---------------------------------------------------------------- データ

class OwnedBag:
    """持ち主がロックされたカバン"""

    def __init__(self, owner, cls, rel, box, now):
        self.owner = owner
        self.cls = cls
        self.rel = rel
        self.box = tuple(box)
        self.state = "with_owner"
        self.features = []
        self.last_seen = now
        self.owner_absent_since = None
        self.missed = 0
        self.lost_since = None
        self.bag_id = ""
        self.provisional = False   # 近くにいた時間だけで決めた仮の持ち主か
        self.clock = OwnerClock()

    @property
    def is_staff(self):
        return self.owner.startswith("S")

    def add_feature(self, feat):
        if feat is None:
            return
        sim = feature_sim(feat, self.features)
        if sim is not None and sim >= FEAT_DIVERSITY:
            return
        self.features.append(feat)
        if len(self.features) > MAX_FEATURES:
            self.features.pop(0)

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("owner", "cls", "rel", "box", "state", "features", "last_seen",
                 "owner_absent_since", "lost_since", "bag_id", "provisional")} | {"clock": self.clock.to_dict()}

    @classmethod
    def from_dict(cls, d):
        bag = cls(d["owner"], d["cls"], np.asarray(d["rel"], dtype=np.float32), d["box"], d["last_seen"])
        for k in ("state", "features", "owner_absent_since", "lost_since", "bag_id", "provisional"):
            setattr(bag, k, d.get(k, getattr(bag, k)))
        bag.clock = OwnerClock.from_dict(d.get("clock", {}))
        # 再起動後は人物の追跡がやり直しになる。置かれていたカバンは固定位置での対応づけを続け、
        # 持たれていたカバンは隠れている扱いにして、持ち主が戻ったときの再検出に任せる
        if bag.state not in ("owner_absent", "lost_suspected", "gone"):
            bag.state = "occluded"
            bag.missed = MAX_MISS
        return bag


class UnownedBag:
    """持ち主がまだ決まっていない検出（仮検出・候補）"""

    def __init__(self, cls, box, frame, now):
        self.cls = cls
        self.box = tuple(box)
        n = CLASS_PARAMS[cls]["confirm_n"]
        self.hits = deque([1], maxlen=n)
        self.confirmed = False
        self.first_frame = frame
        self.last_frame = frame
        self.last_seen = now
        self.clock = OwnerClock()
        self.logged_unassigned = False
        self.from_background = False       # 所持者不明のカバンが動かされたもの（持ち主を決めない）
        self.origin = None                 # 持ち主の決まったカバンの位置から動き出したもの（そのカバン）


class BackgroundBag:
    """起動直後から置いてあるカバン（持ち主は決めず「所持者不明」として表示だけする）"""

    def __init__(self, uid, cls, box, now):
        self.uid = uid               # U1, U2, ...
        self.cls = cls
        self.box = tuple(box)        # 登録した位置（この位置との IoU で対応づける）
        self.cur_box = tuple(box)    # 直近に検出された位置（描画用）
        self.last_seen = now


# ---------------------------------------------------------------- 本体

class BagTracker:
    def __init__(self, state_path="bag_features.pt", events_path="bag_events.csv", lost_dir="lost_items",
                 start_time=None):
        self.state_path = state_path
        self.events_path = events_path
        self.lost_dir = lost_dir
        # 「起動直後」の基準。省略時は最初のフレームを処理した時刻にする
        # （サーバーの起動からカメラがつながるまでの時間を数えないため）
        self.start_time = start_time
        self.frame = 0

        self.owned = {}        # { real_id: [OwnedBag, ...] }
        self.unowned = []      # [UnownedBag]
        self.unowned_locked = []  # このフレームで持ち主が決まった・所持者不明にした検出（フレームの最後に外す）
        self.background = []   # [BackgroundBag] 起動直後から置いてあるカバン（所持者不明）

        self.track_rid = {}          # { track_id: 照合が確定した real_id }（照合待ちの間に数えた時間を移すため）
        self.last_now = None

        self.prof = {"feat_n": 0}
        self.load()

    # ------------------------------------------------------------ 公開メソッド

    def update(self, persons, detections, img=None, now=None):
        """1フレーム分の処理

        persons: [{"track_id", "real_id", "status", "box"}]（照合待ちを含む全人物）
        detections: [(cls, (x0, y0, x1, y1), conf)]（カバンのクラスだけ）
        戻り値: (items_by_real_id, bags_to_draw)
        """
        now = time.time() if now is None else now
        if self.start_time is None:
            self.start_time = now
        self.frame += 1

        dets = [(int(c), tuple(float(v) for v in b), float(conf)) for c, b, conf in detections
                if int(c) in CLASS_PARAMS and conf >= CLASS_PARAMS[int(c)]["conf"]]
        dets = [(c, b) for c, b, _ in self._merge_cross_class(dets)]
        dets = [d for d in dets if not self._match_background(d, now)]

        dt = 0.0 if self.last_now is None else min(max(now - self.last_now, 0.0), DT_MAX)
        self.last_now = now

        self._update_person_states(persons)
        confirmed = {p["real_id"]: p for p in persons if p["status"] in CONFIRMED_STATUSES}
        used = set()

        self._match_with_owner(confirmed, dets, used, img, now)
        self._match_owner_absent(confirmed, dets, used, img, now)
        self._reacquire(confirmed, dets, used, img, now)
        self._update_owned_clocks(persons, img, now, dt)
        remaining = [d for i, d in enumerate(dets) if i not in used]
        self._update_unowned(persons, remaining, img, now, dt)

        return self.items_by_owner(), self._bags_to_draw(now)

    def items_by_owner(self):
        """{ real_id: ["backpack", ...] } ロック済みのカバンのクラス名"""
        return {rid: sorted({BAG_CLASSES[b.cls] + ("?" if b.provisional else "") for b in bags if b.state != "gone"})
                for rid, bags in self.owned.items() if any(b.state != "gone" for b in bags)}

    def rename_owner(self, old_id, new_id):
        """スタッフ登録で real_id が変わったとき、カバンの持ち主も付け替える"""
        bags = self.owned.pop(old_id, [])
        for b in bags:
            b.owner = new_id
            b.bag_id = b.bag_id.replace(old_id, new_id, 1)
            if b.is_staff and b.state == "lost_suspected":
                b.state, b.lost_since = "owner_absent", None
        if bags:
            self.owned.setdefault(new_id, []).extend(bags)
        for tid, rid in list(self.track_rid.items()):
            if rid == old_id:
                self.track_rid[tid] = new_id
        self._rename_pid(old_id, new_id)

    def bag_last_seen(self):
        """{ real_id: カバンが最後に見えた時刻 }（アーカイブの判定に使う）"""
        out = {}
        for rid, bags in self.owned.items():
            for b in bags:
                if b.state != "gone":
                    out[rid] = max(out.get(rid, 0.0), b.last_seen)
        return out

    def lost_items(self, now=None):
        now = time.time() if now is None else now
        items = []
        for bags in self.owned.values():
            for b in bags:
                if b.state == "lost_suspected":
                    items.append({"bag_id": b.bag_id, "real_id": b.owner, "class": BAG_CLASSES[b.cls],
                                  "minutes": int((now - b.owner_absent_since) // 60),
                                  "box": [int(v) for v in b.box]})
        return items

    def save(self):
        try:
            torch.save({"owned": {rid: [b.to_dict() for b in bags] for rid, bags in self.owned.items()}},
                       self.state_path)
        except Exception as e:
            print(f"⚠️ カバンの記録の保存に失敗しました: {e}")

    def load(self):
        if not os.path.exists(self.state_path):
            return
        try:
            data = torch.load(self.state_path, weights_only=False)
            self.owned = {rid: [OwnedBag.from_dict(d) for d in bags] for rid, bags in data.get("owned", {}).items()}
            print(f"👜 カバンの記録を {self.state_path} から読み込みました。")
        except Exception as e:
            print(f"⚠️ カバンの記録の読み込みに失敗しました: {e}")

    # ------------------------------------------------------------ 人物と時間の管理

    @staticmethod
    def _pid(person):
        """時間を数える人の名前。照合が確定していれば real_id、照合待ちなら track_id"""
        if person["status"] in CONFIRMED_STATUSES:
            return person["real_id"]
        return f"t:{person['track_id']}"

    def _all_clocks(self):
        for bags in self.owned.values():
            for b in bags:
                yield b.clock
        for obj in self.unowned:
            yield obj.clock

    def _rename_pid(self, old, new):
        for clock in self._all_clocks():
            clock.rename(old, new)

    def _update_person_states(self, persons):
        """照合が確定した人の、照合待ちの間に数えた時間を real_id へ移す"""
        if len(self.track_rid) > 2000:
            live = {p["track_id"] for p in persons}
            self.track_rid = {t: r for t, r in self.track_rid.items() if t in live}
        for p in persons:
            tid = p["track_id"]
            if p["status"] in CONFIRMED_STATUSES and self.track_rid.get(tid) != p["real_id"]:
                self.track_rid[tid] = p["real_id"]
                self._rename_pid(f"t:{tid}", p["real_id"])

    def _count(self, clock, box, persons, now, dt):
        """このフレームの持ち主の候補に時間を足し、候補（人物）を返す"""
        cand = self._owner_candidate(box, persons)
        if cand is not None and dt > 0:
            clock.add(self._pid(cand), now, dt, box, cand["box"])
        return cand

    # ------------------------------------------------------------ ロック済みのカバン

    def _match_with_owner(self, confirmed, dets, used, img, now):
        """持ち主が映っているカバンを、推定位置（または最後に見えた位置）で対応づける"""
        pairs = []
        for rid, bags in self.owned.items():
            owner = confirmed.get(rid)
            if owner is None:
                continue
            for b in bags:
                if b.state not in ("with_owner", "occluded", "owner_absent", "lost_suspected"):
                    continue
                if b.state in ("owner_absent", "lost_suspected"):
                    # 持ち主が戻ってきた。計測をリセットして with_owner に戻す
                    self._log("owner_returned", b, now)
                    b.state, b.owner_absent_since, b.lost_since = "with_owner", None, None
                    b.missed = 0
                if b.state == "occluded" and b.missed > MAX_MISS:
                    continue  # 長く隠れていたものは、特徴量を使う再検出（_reacquire）に任せる
                # 数フレームだけ検出が途切れたもの（occluded で MAX_MISS 以内）も、推定位置でそのまま対応づける
                pred = from_rel(b.rel, owner["box"])
                # 同じ物がフレームによって backpack と handbag に分かれて検出されるため、クラスは問わない
                for i, (cls, box) in enumerate(dets):
                    s_pred, s_static = iou(pred, box), iou(b.box, box)
                    if s_pred >= MATCH_IOU or s_static >= STATIC_IOU:
                        pairs.append((max(s_pred, s_static), s_static > s_pred, b, i, owner))

        matched = set()
        for score, by_static, b, i, owner in sorted(pairs, key=lambda x: -x[0]):
            if id(b) in matched or i in used:
                continue
            matched.add(id(b))
            used.add(i)
            box = dets[i][1]
            new_rel = to_rel(box, owner["box"])
            # 置いてあるカバン（最後に見えた位置で対応した）は相対位置が変わるので置き換える
            b.rel = new_rel if by_static else (1 - EMA_ALPHA) * b.rel + EMA_ALPHA * new_rel
            b.box, b.last_seen, b.missed, b.state = box, now, 0, "with_owner"

        for rid, bags in self.owned.items():
            owner = confirmed.get(rid)
            for b in bags:
                if id(b) in matched:
                    continue
                if b.state == "with_owner":
                    if owner is None:
                        # 持ち主が画面からいなくなった。直前まで見えていたカバンは固定位置で追う
                        b.state, b.owner_absent_since = "owner_absent", now
                        self._log("owner_absent", b, now)
                        continue
                    b.state, b.missed = "occluded", 0
                if b.state == "occluded":
                    b.missed += 1
                    if owner is not None:
                        b.box = from_rel(b.rel, owner["box"])

    def _match_owner_absent(self, confirmed, dets, used, img, now):
        """持ち主がいないカバンを、固定位置と特徴量で対応づけ、忘れ物の可能性を判定する"""
        for bags in self.owned.values():
            for b in bags:
                if b.state not in ("owner_absent", "lost_suspected"):
                    continue
                best, best_i = 0.0, None
                for i, (cls, box) in enumerate(dets):
                    if i in used:  # クラスは問わない（_match_with_owner と同じ理由）
                        continue
                    s = iou(b.box, box)
                    if s >= STATIC_IOU and s > best:
                        sim = feature_sim(color_feature(img, box), b.features)
                        if sim is None or sim >= FEAT_SIM_MIN:
                            best, best_i = s, i
                if best_i is not None:
                    used.add(best_i)
                    b.box, b.last_seen = dets[best_i][1], now
                elif now - b.last_seen > GAP_SEC:
                    b.state = "gone"
                    self._log("gone", b, now)
                    continue

                if (b.state == "owner_absent" and not b.is_staff
                        and now - b.owner_absent_since >= LOST_SUSPECT_SEC):
                    b.state, b.lost_since = "lost_suspected", now
                    self._log("lost_suspected", b, now)
                    self._save_lost_crop(b, img)

    def _reacquire(self, confirmed, dets, used, img, now):
        """隠れていたカバンが再び見えたとき、持ち主の近さと特徴量で元のカバンに紐づける"""
        for i, (cls, box) in enumerate(dets):
            if i in used:
                continue
            feat = None
            cands = []
            c = center(box)
            for rid, bags in self.owned.items():
                owner = confirmed.get(rid)
                if owner is None:
                    continue
                d = dist_to_box(c, owner["box"]) / box_h(owner["box"])
                for b in bags:
                    if b.state not in ("occluded", "gone"):  # クラスは問わない（特徴量で確かめる）
                        continue
                    if d > CLASS_PARAMS[cls]["reacq_ratio"]:
                        continue
                    if feat is None:
                        feat = color_feature(img, box)
                        self.prof["feat_n"] += 1
                    sim = feature_sim(feat, b.features)
                    if sim is not None and sim < FEAT_SIM_MIN:
                        continue
                    cands.append((sim if sim is not None else 0.0, -d, b, owner))
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if len(cands) >= 2 and cands[0][3] is not cands[1][3]:
                # 別の人のカバンと迷う場合は保留する
                sim_close = cands[0][0] - cands[1][0] < FEAT_AMBIGUOUS
                d0, d1 = -cands[0][1], -cands[1][1]
                dist_close = d0 == d1 or (d1 > 0 and AMBIGUOUS_RANGE[0] <= d0 / d1 <= AMBIGUOUS_RANGE[1])
                if sim_close and dist_close:
                    self._log("reacquire_ambiguous", cands[0][2], now, score=cands[0][0])
                    continue
            sim, _, b, owner = cands[0]
            used.add(i)
            b.box, b.rel, b.last_seen, b.missed, b.state = box, to_rel(box, owner["box"]), now, 0, "with_owner"
            b.add_feature(feat)
            self._log("reacquired", b, now, score=sim)

    def _update_owned_clocks(self, persons, img, now, dt):
        """このフレームで位置の分かった持ち主の決まったカバンについて時間を数え、必要なら持ち主を移す"""
        for bags in list(self.owned.values()):
            for b in list(bags):
                if b.last_seen != now or b.state == "gone":
                    continue
                cand = self._count(b.clock, b.box, persons, now, dt)
                if cand is None or cand["status"] not in CONFIRMED_STATUSES:
                    continue
                pid, sec = b.clock.best_move()
                if pid != cand["real_id"] or sec < OWNER_MOVE_SEC:
                    continue
                if b.provisional:
                    # 仮の持ち主のカバンを、誰かが一緒に持って動いた → その人を持ち主にする
                    self._transfer(b, cand, now, reason="confirmed")
                elif pid != b.owner and sec >= b.clock.move_sec.get(b.owner, 0.0) + OWNER_SWITCH_MARGIN_SEC:
                    self._transfer(b, cand, now, reason="switched")

    def _transfer(self, b, person, now, reason):
        """カバンの持ち主を person にする（仮の持ち主から本の持ち主への格上げも含む）"""
        old, new = b.owner, person["real_id"]
        old_sec = b.clock.move_sec.get(old, 0.0)
        new_sec = b.clock.move_sec.get(new, 0.0)
        if old == new and not b.provisional:
            # 持ち主自身が、対応づけから外れていた自分のカバンを持って動いた（持ち主は変わらない）
            b.rel = to_rel(b.box, person["box"])
            b.state, b.owner_absent_since, b.lost_since, b.missed = "with_owner", None, None, 0
            self._log("reacquired", b, now, score=new_sec)
            return
        if old != new:
            self.owned[old].remove(b)
            if not self.owned[old]:
                del self.owned[old]
            b.owner = new
            same = [x for x in self.owned.get(new, []) if x.cls == b.cls]
            b.bag_id = f"{new}-{BAG_CLASSES[b.cls]}" + (f"{len(same) + 1}" if same else "")
            self.owned.setdefault(new, []).append(b)
        b.provisional = False
        b.rel = to_rel(b.box, person["box"])
        b.state, b.owner_absent_since, b.lost_since, b.missed = "with_owner", None, None, 0
        self._log_event("owner_changed", new, b.cls, b.box, now, bag_id=b.bag_id,
                        detail=f"{reason} {old}->{new} move {old_sec:.1f}s/{new_sec:.1f}s")

    # ------------------------------------------------------------ 持ち主の付いていない検出

    @staticmethod
    def _merge_cross_class(dets):
        """同じ物が backpack と handbag の両方で検出されたとき、信頼度の高い方だけを残す

        YOLO の NMS はクラスごとに行われるため、クラスが違うと重なった枠が両方残る
        """
        kept = []
        for d in sorted(dets, key=lambda x: -x[2]):
            if all(iou(d[1], k[1]) < CROSS_CLASS_IOU for k in kept):
                kept.append(d)
        return kept

    def _match_background(self, det, now):
        """起動直後から置いてあるカバンの検出なら、その位置と時刻を更新して True を返す

        同じ物がフレームによって backpack と handbag に分かれて検出されるため、クラスは問わない
        """
        _, box = det
        for bg in self.background:
            if iou(box, bg.box) >= STATIC_IOU:
                bg.cur_box, bg.last_seen = box, now
                return True
        return False

    def _update_unowned(self, persons, dets, img, now, dt):
        # 前フレームの検出と IoU で対応づける
        matched_objs = set()
        for cls, box in dets:
            best, best_obj = 0.0, None
            for obj in self.unowned:
                if obj.cls != cls or id(obj) in matched_objs:
                    continue
                s = iou(obj.box, box)
                if s >= TENTATIVE_IOU and s > best:
                    best, best_obj = s, obj
            if best_obj is None:
                best_obj = UnownedBag(cls, box, self.frame, now)
                # 所持者不明のカバンの位置から動き出したものは、誰が持っても持ち主にしない
                best_obj.from_background = any(iou(box, bg.cur_box) >= TENTATIVE_IOU for bg in self.background)
                best_obj.origin = self._origin_bag(cls, box, now)
                self.unowned.append(best_obj)
            else:
                best_obj.hits.append(1)
            best_obj.box, best_obj.last_frame, best_obj.last_seen = box, self.frame, now
            matched_objs.add(id(best_obj))
            self._vote(best_obj, persons, img, now, dt)

        for obj in self.unowned:
            if id(obj) not in matched_objs:
                obj.hits.append(0)

        kept = []
        for obj in self.unowned:
            if obj not in self.unowned_locked and now - obj.last_seen <= UNOWNED_DROP_SEC:
                kept.append(obj)
            elif obj not in self.unowned_locked and obj.confirmed and not obj.logged_unassigned:
                self._log_event("unassigned", "", obj.cls, obj.box, now, detail="dropped")
        self.unowned = kept
        self.unowned_locked = []

    def _origin_bag(self, cls, box, now):
        """持ち主の決まったカバンが、対応づけから外れる位置まで動かされたもの（持ち去りなど）なら、そのカバン"""
        for bags in self.owned.values():
            for b in bags:
                if b.last_seen != now and b.state != "gone" and iou(b.box, box) >= TENTATIVE_IOU:
                    return b
        return None

    def _vote(self, obj, persons, img, now, dt):
        p = CLASS_PARAMS[obj.cls]
        if not obj.confirmed:
            if sum(obj.hits) < p["confirm_k"]:
                return
            obj.confirmed = True

        # 起動直後から映っているカバンは、近くに人がいてもいなくても持ち主を決めない（P3・P4）。
        # 「所持者不明」として登録し、見えている間は表示する（後から誰かが持っても持ち主にしない）
        if now < self.start_time + BG_SEC:
            bg = BackgroundBag(f"U{len(self.background) + 1}", obj.cls, obj.box, now)
            self.background.append(bg)
            self.unowned_locked.append(obj)
            self._log_event("background", "", bg.cls, bg.box, now, bag_id=bg.uid)
            return

        if obj.from_background:
            return
        cand = self._count(obj.clock, obj.box, persons, now, dt)
        if cand is None or cand["status"] not in CONFIRMED_STATUSES:
            return
        rid = cand["real_id"]

        pid, sec = obj.clock.best_move()
        origin = obj.origin if obj.origin is not None and obj.origin.state != "gone" else None
        if pid == rid and sec >= OWNER_MOVE_SEC:
            if origin is not None and origin.owner != rid and not origin.provisional:
                # 持ち主の決まったカバンを別の人が持って動いた。今の持ち主より長く一緒に動いたら入れ替える
                if sec < origin.clock.move_sec.get(origin.owner, 0.0) + OWNER_SWITCH_MARGIN_SEC:
                    return
            self._lock(obj, cand, img, now, provisional=False, origin=origin)
        elif origin is None and obj.clock.provisional() == rid and obj.clock.best_move()[1] < OWNER_MOVE_SEC:
            self._lock(obj, cand, img, now, provisional=True, origin=None)

    def _lock(self, obj, person, img, now, provisional, origin):
        rid = person["real_id"]
        if origin is not None:
            # 元のカバンの記録（特徴量・数えた時間）を引き継いで持ち主を移す
            for k, v in obj.clock.move_sec.items():
                origin.clock.move_sec[k] = max(origin.clock.move_sec.get(k, 0.0), v)
            for k, v in obj.clock.near_sec.items():
                origin.clock.near_sec[k] = max(origin.clock.near_sec.get(k, 0.0), v)
            origin.box, origin.last_seen = obj.box, now
            origin.add_feature(color_feature(img, obj.box))
            self._transfer(origin, person, now, reason="carried")
            self.unowned_locked.append(obj)
            return

        bag = OwnedBag(rid, obj.cls, to_rel(obj.box, person["box"]), obj.box, now)
        bag.provisional = provisional
        bag.clock = obj.clock
        bag.add_feature(color_feature(img, obj.box))
        self.prof["feat_n"] += 1
        same = [b for b in self.owned.get(rid, []) if b.cls == obj.cls]
        bag.bag_id = f"{rid}-{BAG_CLASSES[obj.cls]}" + (f"{len(same) + 1}" if same else "")
        self.owned.setdefault(rid, []).append(bag)
        self.unowned_locked.append(obj)
        sec = obj.clock.near_sec.get(rid, 0.0) if provisional else obj.clock.move_sec.get(rid, 0.0)
        self._log_event("locked", rid, bag.cls, bag.box, now, score=sec, bag_id=bag.bag_id,
                        detail=f"{'provisional near' if provisional else 'move'} {sec:.1f}s")
        print(f"👜 [BAG] locked | {bag.bag_id} {BAG_CLASSES[bag.cls]}{'（仮）' if provisional else ''} | {sec:.1f}s")

    def _owner_candidate(self, box, persons):
        best_c, best = 0.0, None
        for p in persons:
            c = containment(box, p["box"])
            if c >= CONTAIN_TH and (c > best_c or (c == best_c and best is not None and
                                                   np.hypot(*np.subtract(center(box), center(p["box"]))) <
                                                   np.hypot(*np.subtract(center(box), center(best["box"]))))):
                best_c, best = c, p
        if best is not None:
            return best

        c = center(box)
        dists = sorted(((dist_to_box(c, p["box"]), p) for p in persons
                        if dist_to_box(c, p["box"]) <= DIST_RATIO * box_h(p["box"])), key=lambda x: x[0])
        if not dists:
            return None
        if len(dists) >= 2 and dists[1][0] > 0:
            ratio = dists[0][0] / dists[1][0]
            if AMBIGUOUS_RANGE[0] <= ratio <= AMBIGUOUS_RANGE[1]:
                return None
        elif len(dists) >= 2:
            return None  # 2人とも距離 0（枠の内側）で差がない
        return dists[0][1]

    # ------------------------------------------------------------ 描画用の情報と記録

    def _bags_to_draw(self, now):
        out = []
        for bags in self.owned.values():
            for b in bags:
                if b.state == "with_owner" or (b.state == "owner_absent" and now - b.last_seen <= 1.0):
                    # owner_absent でも見えていない間（持ち主と一緒に出ていった可能性）は描かない
                    style = "solid"
                elif b.state == "occluded" and b.missed <= MAX_MISS:
                    style = "dashed"
                elif b.state == "lost_suspected":
                    style = "lost"
                else:
                    continue
                minutes = int((now - b.owner_absent_since) // 60) if b.owner_absent_since else 0
                out.append({"box": tuple(int(v) for v in b.box), "owner": b.owner, "key": b.bag_id,
                            "label": f"ID:{b.owner}{'?' if b.provisional else ''} {BAG_CLASSES[b.cls]}",
                            "style": style, "minutes": minutes})
        for bg in self.background:
            if now - bg.last_seen <= 1.0:  # 見えている間だけ（持ち去られた・隠れたら消える）
                out.append({"box": tuple(int(v) for v in bg.cur_box), "owner": None, "key": bg.uid,
                            "label": f"Unknown {BAG_CLASSES[bg.cls]}", "style": "unknown", "minutes": 0})
        # 持ち主がまだ決まっていないカバン（判定中・持ち主にできなかったもの）。
        # 「検出されていない」のか「持ち主が決まらない」のかを画面で見分けるため、このフレームで
        # 検出された間だけ描く。誤検出のちらつきを避けるため、カバンとして確定したものに限る
        for obj in self.unowned:
            if obj.confirmed and obj.last_frame == self.frame:
                out.append({"box": tuple(int(v) for v in obj.box), "owner": None, "key": f"pending:{id(obj)}",
                            "label": f"{BAG_CLASSES[obj.cls]}?", "style": "pending", "minutes": 0})
        return out

    def _save_lost_crop(self, bag, img):
        if img is None:
            return
        h, w = img.shape[:2]
        x0, y0 = max(0, int(bag.box[0])), max(0, int(bag.box[1]))
        x1, y1 = min(w, int(bag.box[2])), min(h, int(bag.box[3]))
        if x1 <= x0 or y1 <= y0:
            return
        os.makedirs(self.lost_dir, exist_ok=True)
        name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{bag.bag_id}.jpg"
        cv2.imwrite(os.path.join(self.lost_dir, name), img[y0:y1, x0:x1])

    def _log(self, event, bag, now, score=None):
        self._log_event(event, bag.owner, bag.cls, bag.box, now, score=score, bag_id=bag.bag_id)

    def _log_event(self, event, real_id, cls, box, now, score=None, bag_id="", detail=""):
        new = not os.path.exists(self.events_path)
        try:
            with open(self.events_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["Timestamp", "Event", "Bag_ID", "Real_ID", "Class", "Box", "Score", "Detail"])
                w.writerow([datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"), event, bag_id, real_id,
                            BAG_CLASSES.get(cls, cls), " ".join(str(int(v)) for v in box),
                            "" if score is None else f"{score:.3f}", detail])
        except OSError as e:
            print(f"⚠️ bag_events.csv への記録に失敗しました: {e}")
        if event in ("reacquired", "owner_absent", "lost_suspected", "owner_returned", "gone", "owner_changed"):
            print(f"👜 [BAG] {event} | {bag_id or real_id} {BAG_CLASSES.get(cls, cls)}"
                  + ("" if score is None else f" | score:{score:.2f}") + (f" | {detail}" if detail else ""))
