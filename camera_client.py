"""カメラの映像を JPEG にして server.py（/ws/upload）へ送り続ける

カメラは MJPEG で開く。USB カメラの多くは、非圧縮（YUYV）だと 1280x720 で 10fps しか出ないが、
MJPEG（カメラの中で圧縮する方式）なら 30fps を出せるため。

使い方:
    python camera_client.py <接続先>                    # カメラ 0 番を 1280x720・30fps で送る
    python camera_client.py <接続先> --camera 1         # 別のカメラ（内蔵と USB の切り替えなど）
    python camera_client.py <接続先> --source <URL/動画> # 配信 URL や動画ファイルを送る（検証用）

<接続先> は server.py の起動時に表示される「カメラの接続先」。
ws:// と /ws/upload は省略できる（例: 133.72.132.28:18011）。省略時は環境変数 SERVER_URI、
それも無ければ ws://localhost:8000/ws/upload。
"""
import argparse
import asyncio
import os
import sys
import time

import cv2
import websockets

DEFAULT_SERVER_URI = "ws://localhost:8000/ws/upload"
STATS_INTERVAL_SEC = 5.0  # 取得・送信の fps を表示する間隔


def resolve_server_uri(value):
    """"host:port" だけでも受け付け、ws://host:port/ws/upload の形にそろえる"""
    value = value.strip()
    if not value:
        return DEFAULT_SERVER_URI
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
        print("⚠️ 要求した解像度になっていません。カメラが対応する解像度を --width/--height で指定してください。")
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


def parse_args():
    p = argparse.ArgumentParser(description="カメラの映像を server.py へ送る")
    p.add_argument("server", nargs="?", default=os.environ.get("SERVER_URI", ""),
                   help="接続先（例: 133.72.132.28:18011）。省略時は環境変数 SERVER_URI か localhost:8000")
    p.add_argument("--camera", type=int, default=0, help="カメラの番号（既定: 0）")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=70,
                   help="送る JPEG の画質 1-100（既定: 70）。通信が追いつかないときは下げる")
    p.add_argument("--source", help="カメラの代わりに使う配信 URL か動画ファイル（検証用）")
    return p.parse_args()


async def main():
    args = parse_args()
    server_uri = resolve_server_uri(args.server)

    pace_fps = 0.0
    if args.source:
        cap = open_source(args.source)
        if cap is not None and os.path.isfile(args.source):
            pace_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = open_camera(args.camera, args.width, args.height, args.fps)
    if cap is None:
        print("❌ エラー: カメラ（入力）を開けませんでした。--camera の番号を確かめてください。")
        return

    print(f"🎥 サーバー({server_uri})へ映像を送ります...")
    try:
        await stream(cap, server_uri, args.quality, pace_fps)
    finally:
        cap.release()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 カメラ送信を終了します。")
