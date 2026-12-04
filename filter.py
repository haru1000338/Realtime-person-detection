import time
from collections import defaultdict

import cv2
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

import reid

from bag_tracker import BAG_CLASSES, BagTracker
from id_manager import IDManager
from visualizer import Visualizer
from zone_analytics import ZoneAnalytics

def adjust_contrast_brightness(img, contrast=1.0, brightness=0):
    """コントラストと明るさを調整"""
    return cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)


# 区間ごとの処理時間を測る（True のとき、PROFILE_EVERY フレームごとに平均をターミナルに出す）
PROFILE = True
PROFILE_EVERY = 300
_prof_sum = defaultdict(float)
_prof_count = 0
_prof_max = 0.0
_prof_persons = 0


def _prof_report(times, n_persons):
    """1フレーム分の区間時間を足し込み、PROFILE_EVERY フレームごとに平均[ms]を表示する"""
    global _prof_count, _prof_persons
    global _prof_max
    for k, v in times.items():
        _prof_sum[k] += v
    _prof_persons += n_persons
    total = sum(times.values())
    _prof_max = max(_prof_max, total)
    _prof_count += 1
    if _prof_count >= PROFILE_EVERY:
        avg = {k: v / _prof_count * 1000 for k, v in _prof_sum.items()}
        # 平均だけだと一瞬の引っかかりが見えないので、合計の最大値も出す
        print("⏱ [profile] " + " | ".join(f"{k}: {v:.1f}ms" for k, v in avg.items())
              + f" | total: {sum(avg.values()):.1f}ms | total_max: {_prof_max * 1000:.1f}ms")
        # reid の内訳: OSNet の特徴量抽出と照合（_find_best_match）。回数は区間全体の合計
        p = id_manager.prof
        ext_ms = p["extract_sec"] / p["extract_n"] * 1000 if p["extract_n"] else 0.0
        match_ms = p["match_sec"] / p["match_n"] * 1000 if p["match_n"] else 0.0
        pool_feats = sum(len(v) for v in id_manager.active_visitors.values())
        print(f"   └ 人数/フレーム: {_prof_persons / _prof_count:.2f} | "
              f"抽出: {int(p['extract_n'])}回 × {ext_ms:.2f}ms | 照合: {int(p['match_n'])}回 × {match_ms:.2f}ms | "
              f"来場者プール: {len(id_manager.active_visitors)}人 / {pool_feats}特徴量")
        p.clear()
        _prof_persons = 0
        _prof_sum.clear()
        _prof_count = 0
        _prof_max = 0.0


# 人物検出に使う YOLO の重み（server.py・camtest.py もここを参照する）
MODEL_PATH = "yolo26s.pt"

PERSON_CLASS = 0
DETECT_CLASSES = [PERSON_CLASS, *BAG_CLASSES]

id_manager = IDManager()
zone_analytics = ZoneAnalytics()
visualizer = Visualizer()
bag_tracker = BagTracker()

# 人物だけを追跡する ByteTrack。model.track() にカバンまで渡すと、ByteTrack はクラスを区別せずに
# 枠を対応づけるため、人物とカバンの枠が対応づいて track_id が入れ替わる恐れがある（設計書 §4）
_person_tracker = BYTETracker(IterableSimpleNamespace(**YAML.load("bytetrack.yaml")))

def process_frame(model, img, heatmap_generator, data_logger, show_heatmap=True):
    """1フレームの画像を受け取り、追跡（トラッキング）と描画を行う"""
    t = {"yolo+track": 0.0, "reid": 0.0, "bag": 0.0, "zone": 0.0, "heatmap": 0.0, "draw": 0.0}
    t0 = time.perf_counter()
    source_img = adjust_contrast_brightness(img, contrast=1.0, brightness=0)

    # 人物とカバンを 1 回の推論でまとめて検出し、人物だけを ByteTrack に渡す
    # conf は ByteTrack 第2段（track_low_thresh）に合わせる。追跡開始の閾値は bytetrack.yaml 側で管理
    results = model.predict(source_img, conf=0.1, classes=DETECT_CLASSES, verbose=False)
    det = results[0].boxes.cpu().numpy()
    is_person = det.cls == PERSON_CLASS
    tracks = _person_tracker.update(det[is_person], source_img)
    bag_dets = [(int(c), b, float(s)) for c, b, s in zip(det.cls[~is_person], det.xyxy[~is_person], det.conf[~is_person])]
    t["yolo+track"] = time.perf_counter() - t0
    processed_results = []
    current_foot_positions = []  # 現在のフレームでの足の位置を保存するリスト
    raw_tracks = []

    if len(tracks):
        # tracks の各行: x0, y0, x1, y1, track_id, score, cls, 検出のインデックス
        live_track_ids = set(tracks[:, 4].astype(int).tolist())

        for row in tracks:
            x0, y0, x1, y1 = map(int, row[:4])
            track_id, score = int(row[4]), float(row[5])
            crop_y0, crop_y1 = max(0, y0), min(source_img.shape[0], y1)
            crop_x0, crop_x1 = max(0, x0), min(source_img.shape[1], x1)
            crop_img = source_img[crop_y0:crop_y1, crop_x0:crop_x1]

            # 🌟 IDマネージャーの判定を実行（カバンが映っている人はアーカイブしない）
            t1 = time.perf_counter()
            id_result = id_manager.resolve(track_id, crop_img, live_track_ids, bag_tracker.bag_last_seen())
            t["reid"] += time.perf_counter() - t1
            
            foot_x = int((x0 + x1) / 2)
            foot_y = int(y1)

            current_foot_positions.append((foot_x, foot_y))
            processed_results.append((x0, y0, x1, y1, score, track_id))

            # raw_tracksの辞書にAIの判定結果をフルセットで詰め込む！
            raw_tracks.append({
                "track_id": track_id,
                "real_id": id_result.real_id,          # CSV用
                "status": id_result.status,            # CSV用
                "reid_score": id_result.score,         # CSV用
                "real_status": id_result.status,       # visualizer描画用（元のまま）
                "label": id_result.label,              # visualizer描画用
                "box": (x0, y0, x1, y1),
                "score": score,
                "foot_point": (foot_x, foot_y),
            })

    # カバンを持ち主に紐づける（持ち物の一覧は zone_analytics 経由で CSV に、描画は visualizer に渡す）
    t1 = time.perf_counter()
    items_by_owner, bags_to_draw = bag_tracker.update(raw_tracks, bag_dets, source_img)
    for track in raw_tracks:
        track["items"] = items_by_owner.get(track["real_id"], [])
    t["bag"] = time.perf_counter() - t1

    # ここで raw_tracks を zone_analytics に渡す。この中で logger に命令が飛ぶ！
    t1 = time.perf_counter()
    annotated_tracks, booths = zone_analytics.update(raw_tracks, source_img.shape, data_logger)
    t2 = time.perf_counter()
    annotated_img = heatmap_generator.apply(source_img, current_foot_positions, show=show_heatmap)
    t3 = time.perf_counter()
    annotated_img = visualizer.draw(annotated_img, booths, annotated_tracks, bags_to_draw)
    t4 = time.perf_counter()
    t["zone"], t["heatmap"], t["draw"] = t2 - t1, t3 - t2, t4 - t3

    if PROFILE:
        _prof_report(t, len(raw_tracks))

    return annotated_img, processed_results

def register_largest_as_staff(img, results):
    """process_frame の追跡結果から最大の人物をスタッフ登録し、IDを返す（登録できなければ None）"""
    if not results:
        return None
    x0, y0, x1, y1, _, track_id = max(results, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    crop = img[max(0, y0):min(img.shape[0], y1), max(0, x0):min(img.shape[1], x1)]
    if crop.shape[0] == 0 or crop.shape[1] <= 10:
        return None
    old_id = id_manager.track_to_real_id.get(track_id)
    new_staff_id = id_manager.register_staff(reid.get_feature(crop), track_id)
    if old_id:
        # 来場者として持っていたカバンもスタッフ ID に引き継ぐ
        bag_tracker.rename_owner(old_id, new_staff_id)
    return new_staff_id
