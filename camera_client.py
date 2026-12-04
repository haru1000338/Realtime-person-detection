"""カメラの映像を JPEG にして server.py（/ws/upload）へ送り続ける

実行条件は下の「設定」の変数を書き換えて変える。実行は python camera_client.py のみ。
（接続先だけは引数でも渡せる: python camera_client.py 133.72.132.28:18011）

カメラは MJPEG で開く。USB カメラの多くは、非圧縮（YUYV）だと 1280x720 で 10fps しか出ないが、
MJPEG（カメラの中で圧縮する方式）なら 30fps を出せるため。
"""
import asyncio
import os
import sys
import time

import cv2
import websockets

# ===================== 設定（ここを書き換えて実行条件を変える） =====================
# 接続先。server.py の起動時に表示される「カメラの接続先」。ws:// と /ws/upload は省略可
SERVER_URI = "ws://localhost:8000/ws/upload"

# 入力。数字ならカメラの番号（内蔵カメラと USB カメラの切り替えなど）。
# 文字列なら配信 URL か動画ファイル（例: "http://192.168.0.21:20240/?action=stream"、"tests/sample.avi"）
VIDEO_SOURCE = 0

# カメラに要求する解像度と fps（VIDEO_SOURCE がカメラの番号のときだけ使う）
WIDTH = 1280
HEIGHT = 720
FPS = 30

# 送る JPEG の画質 1-100。通信が追いつかない（送信の fps が下がる）ときは下げる
JPEG_QUALITY = 70
# ==================================================================================

STATS_INTERVAL_SEC = 5.0  # 取得・送信の fps を表示する間隔


def resolve_server_uri(value):
    """"host:port" だけでも受け付け、ws://host:port/ws/upload の形にそろえる"""
    value = value.strip()
    if not value:
        value = SERVER_URI
    if "://" not in value:
        value = "ws://" + value
    if value.rstrip("/").count("/") == 2:  # パスが無い（ws://host:port）
        value = value.rstrip("/") + "/ws/upload"
    return value


def fourcc_str(value):
    return int(value).to_bytes(4, "little").decode("ascii", "replace")


def open_camera(index, width, height, fps):
    """カメラを MJPEG・指定の解像度と fps で開き、実際に適用された設定を表示する"""
    # Windows の既定（MSMF）は MJPEG の指定を無視することがあるため DirectShow を使う
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    # FOURCC は解像度より先に指定する（後にすると反映されないバックエンドがある）
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 古いフレームを溜めず、常に最新を送る

    got_fourcc = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
    got_w, got_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    got_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"📷 カメラ {index}: 形式 {got_fourcc} / {got_w}x{got_h} / {got_fps:.0f}fps"
          f"（要求: MJPG / {width}x{height} / {fps}fps）")
    if got_fourcc != "MJPG":
        print("⚠️ MJPEG で開けませんでした。解像度によっては fps が大きく下がります（YUYV の 720p は 10fps など）。")
    if (got_w, got_h) != (width, height):
        print("⚠️ 要求した解像度になっていません。カメラが対応する解像度を WIDTH / HEIGHT に指定してください。")
    return cap


def open_source(source):
    """配信 URL・動画ファイルを開く（形式はそのまま受け取る）"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return None
    print(f"🎞 入力: {source}（{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}）")
    return cap


async def stream(cap, server_uri, quality, pace_fps):
    """接続が切れたら 2 秒おきに再接続しながら、フレームを送り続ける"""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    while True:
        try:
            async with websockets.connect(server_uri, max_size=None) as websocket:
                print("✅ サーバーと接続しました。送信を開始します。")
                read_n = sent_n = sent_bytes = 0
                t_stats = t_prev = time.perf_counter()
                while True:
                    # 読み込みはカメラの fps で待たされるので、別スレッドで行い通信を止めない
                    ret, frame = await asyncio.to_thread(cap.read)
                    if not ret:
                        await asyncio.sleep(0.1)
                        continue
                    read_n += 1

                    ok, buffer = cv2.imencode(".jpg", frame, encode_param)
                    if not ok:
                        continue
                    data = buffer.tobytes()
                    await websocket.send(data)
                    sent_n += 1
                    sent_bytes += len(data)

                    now = time.perf_counter()
                    if pace_fps:  # 動画ファイルは読み込みに待ちが無いため、元の fps に合わせて送る
                        wait = 1.0 / pace_fps - (now - t_prev)
                        if wait > 0:
                            await asyncio.sleep(wait)
                        now = time.perf_counter()
                    t_prev = now

                    if now - t_stats >= STATS_INTERVAL_SEC:
                        dt = now - t_stats
                        print(f"📊 取得 {read_n / dt:.1f}fps / 送信 {sent_n / dt:.1f}fps / "
                              f"{sent_bytes / dt / 1024:.0f}KB/s（1枚 {sent_bytes / max(sent_n, 1) / 1024:.0f}KB）")
                        read_n = sent_n = sent_bytes = 0
                        t_stats = now
        except websockets.exceptions.ConnectionClosed:
            print("⚠️ サーバーから切断されました。再接続します...")
        except (ConnectionRefusedError, OSError) as e:
            print(f"⚠️ サーバーに接続できません（{e}）。サーバーの起動を待っています...")
        except Exception as e:
            print(f"エラーが発生しました: {e}")
        await asyncio.sleep(2)


async def main():
    server_uri = resolve_server_uri(sys.argv[1] if len(sys.argv) > 1 else "")

    pace_fps = 0.0
    if isinstance(VIDEO_SOURCE, int):
        cap = open_camera(VIDEO_SOURCE, WIDTH, HEIGHT, FPS)
    else:
        cap = open_source(VIDEO_SOURCE)
        if cap is not None and os.path.isfile(VIDEO_SOURCE):
            pace_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if cap is None:
        print("❌ エラー: カメラ（入力）を開けませんでした。VIDEO_SOURCE を確かめてください。")
        return

    print(f"🎥 サーバー({server_uri})へ映像を送ります...")
    try:
        await stream(cap, server_uri, JPEG_QUALITY, pace_fps)
    finally:
        cap.release()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 カメラ送信を終了します。")
