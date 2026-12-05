import contextlib
import os
import socket
import cv2
import uvicorn
import asyncio
import numpy as np
import time  # 🌟 NEW: FPS計測用に追加
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from ultralytics import YOLO

# AI推論用のモジュールをインポート
from filter import MODEL_PATH, bag_tracker, process_frame, id_manager, register_largest_as_staff
from heatmap import HeatmapGenerator
from logger import DataLogger

@contextlib.asynccontextmanager
async def lifespan(app):
    # カメラの映像を処理するループは、サーバー全体で 1 つだけ動かす（タブの数とは関係なく）
    task = asyncio.create_task(processing_loop())
    try:
        yield
    finally:
        global stopping
        stopping = True
        await task


app = FastAPI(lifespan=lifespan)

latest_raw_frame = None
trigger_register = False  # 🌟 Webボタンが押されたかを判定するフラグ

# 停止の指示（Ctrl+C / SIGTERM）を受けたら True にする。
# 映像の配信（/video_feed）とカメラの受信（/ws/upload）は終わりのないループなので、
# これを見て自分から抜けないと uvicorn が「接続が閉じるのを待つ」状態で止まり続ける
stopping = False

# 🌟 NEW: UIトグル用のグローバル状態
show_heatmap_state = True
show_metrics_state = False

# --- 1. ブラウザに表示するWeb画面（HTML） ---
html_page = """
<!DOCTYPE html>
<html>
    <head>
        <title>TrackEye</title>
        <style>
            body { font-family: sans-serif; text-align: center; background-color: #222; color: white; margin: 0; padding: 20px; }
            h2 { color: #00ffcc; }
            /* 操作ボタンは右上のメニュー（☰）にしまい、普段は見せない */
            #menu-toggle { position: fixed; top: 15px; right: 15px; z-index: 11; width: 44px; height: 44px; font-size: 22px; line-height: 1; color: white; background-color: #444; border: none; border-radius: 8px; cursor: pointer; opacity: 0.6; }
            #menu-toggle:hover, #menu-toggle[aria-expanded="true"] { opacity: 1; }
            #menu { display: none; position: fixed; top: 65px; right: 15px; z-index: 10; flex-direction: column; gap: 10px; padding: 12px; background-color: #333; border: 1px solid #555; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.6); }
            #menu.open { display: flex; }
            #menu .btn { width: 100%; text-align: left; }
            .btn { padding: 15px 30px; font-size: 16px; font-weight: bold; color: white; border: none; border-radius: 8px; cursor: pointer; transition: 0.2s; }
            .btn-blue { background-color: #007bff; }
            .btn-blue:hover { background-color: #0056b3; transform: scale(1.05); }
            .btn-orange { background-color: #ff9800; }
            .btn-orange:hover { background-color: #e68a00; transform: scale(1.05); }
            img { max-width: 90%; border: 3px solid #555; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.5); }
            #status-msg { color: #00ffcc; font-weight: bold; height: 24px; margin-bottom: 10px; }
            #lost-items { display: none; max-width: 90%; margin: 0 auto 15px; padding: 10px 15px; border: 2px solid #ff9800; border-radius: 8px; background-color: #3a2a10; color: #ffcc80; text-align: left; }
            #lost-items h3 { margin: 0 0 6px; color: #ff9800; font-size: 16px; }
            #lost-items ul { margin: 0; padding-left: 20px; }
        </style>
    </head>
    <body>
        <h2>TrackEye</h2>
        
        <button id="menu-toggle" aria-label="メニュー" aria-expanded="false" onclick="toggleMenu(event)">☰</button>
        <div id="menu">
            <button class="btn btn-blue" onclick="registerStaff(); closeMenu();">📸 スタッフ登録 (s)</button>
            <button class="btn btn-orange" onclick="toggleHeatmap(); closeMenu();">🔥 ヒートマップ切替 (h)</button>
            <button class="btn btn-orange" onclick="toggleMetrics(); closeMenu();">📊 デバッグ表示切替 (i)</button>
        </div>
        
        <div id="status-msg"></div>

        <div id="lost-items">
            <h3>👜 忘れ物の可能性</h3>
            <ul id="lost-list"></ul>
        </div>
        
        <img src="/video_feed" />

        <script>
            function toggleMenu(event) {
                event.stopPropagation();
                const open = document.getElementById('menu').classList.toggle('open');
                document.getElementById('menu-toggle').setAttribute('aria-expanded', open);
            }

            function closeMenu() {
                document.getElementById('menu').classList.remove('open');
                document.getElementById('menu-toggle').setAttribute('aria-expanded', 'false');
            }

            // メニューの外をクリックしたら閉じる
            document.addEventListener('click', function(event) {
                if (!document.getElementById('menu').contains(event.target)) closeMenu();
            });

            function showMessage(msg) {
                const el = document.getElementById('status-msg');
                el.innerText = msg;
                setTimeout(() => { el.innerText = ''; }, 3000);
            }

            function registerStaff() {
                fetch('/api/register', { method: 'POST' })
                .then(response => response.json())
                .then(data => { showMessage(data.message); })
                .catch(error => { showMessage('⚠️ 通信エラーが発生しました'); });
            }

            function toggleHeatmap() {
                fetch('/api/toggle_heatmap', { method: 'POST' })
                .then(response => response.json())
                .then(data => { showMessage(data.message); })
                .catch(error => { showMessage('⚠️ 通信エラーが発生しました'); });
            }

            function toggleMetrics() {
                fetch('/api/toggle_metrics', { method: 'POST' })
                .then(response => response.json())
                .then(data => { showMessage(data.message); })
                .catch(error => { showMessage('⚠️ 通信エラーが発生しました'); });
            }

            const CLASS_JA = { backpack: 'リュック', handbag: 'ハンドバッグ' };

            function refreshLostItems() {
                fetch('/api/lost_items')
                .then(response => response.json())
                .then(data => {
                    const box = document.getElementById('lost-items');
                    const list = document.getElementById('lost-list');
                    list.innerHTML = '';
                    data.items.forEach(item => {
                        const li = document.createElement('li');
                        li.textContent = `${item.real_id} の${CLASS_JA[item.class] || item.class}（持ち主が映らなくなってから ${item.minutes} 分）`;
                        list.appendChild(li);
                    });
                    box.style.display = data.items.length ? 'block' : 'none';
                })
                .catch(() => {});
            }
            refreshLostItems();
            setInterval(refreshLostItems, 3000);

            document.addEventListener('keydown', function(event) {
                if (event.key === 'Escape') closeMenu();
                if (event.key === 's' || event.key === 'S') registerStaff();
                if (event.key === 'h' || event.key === 'H') toggleHeatmap();
                if (event.key === 'i' || event.key === 'I') toggleMetrics();
            });
        </script>
    </body>
</html>
"""

@app.get("/")
async def index():
    return HTMLResponse(content=html_page)

@app.post("/api/register")
async def api_register():
    global trigger_register
    trigger_register = True
    return JSONResponse(content={"message": "✅ 登録処理を受け付けました。"})

@app.post("/api/toggle_heatmap")
async def api_toggle_heatmap():
    global show_heatmap_state
    show_heatmap_state = not show_heatmap_state
    state_str = "ON" if show_heatmap_state else "OFF"
    return JSONResponse(content={"message": f"🔥 ヒートマップ表示を {state_str} にしました。"})

@app.post("/api/toggle_metrics")
async def api_toggle_metrics():
    global show_metrics_state
    show_metrics_state = not show_metrics_state
    state_str = "ON" if show_metrics_state else "OFF"
    return JSONResponse(content={"message": f"📊 デバッグ表示を {state_str} にしました。"})

@app.get("/api/lost_items")
async def api_lost_items():
    """持ち主が映らないまま一定時間映り続けているカバンの一覧"""
    return JSONResponse(content={"items": bag_tracker.lost_items()})

@app.websocket("/ws/upload")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    global latest_raw_frame
    print("✅ カメラからの専用回線（WebSocket）が繋がりました！")
    try:
        while not stopping:
            try:
                # 停止の指示に気づけるよう、受信を 0.5 秒ごとに区切る
                data = await asyncio.wait_for(websocket.receive_bytes(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            nparr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                latest_raw_frame = img
    except WebSocketDisconnect:
        print("🔌 カメラとの通信が切断されました。")
        return
    # サーバー停止のため、こちらから閉じる（1001 = Going Away）
    try:
        await websocket.close(code=1001)
    except Exception:
        pass
    print("🔌 サーバー停止のため、カメラとの通信を閉じました。")

# --- 2. 映像とAI処理を回し続けるエンジン ---
# 処理済みの最新フレーム（JPEG）。processing_loop が 1 枚処理するたびに差し替え、
# 開いているすべてのタブ（/video_feed）が同じものを受け取る
latest_jpeg = None
frame_ready = asyncio.Event()  # 新しいフレームができたら set し、次の Event に差し替える


def _publish(jpeg):
    """処理済みフレームを差し替え、待っているすべてのタブを起こす"""
    global latest_jpeg, frame_ready
    latest_jpeg = jpeg
    ready, frame_ready = frame_ready, asyncio.Event()
    ready.set()


async def processing_loop():
    """カメラから届いた最新の 1 枚を処理し続ける（サーバー全体で 1 つ）

    以前は /video_feed（ブラウザのタブ）ごとにこのループとモデルを作っていたため、
    タブが増えるとカメラのフレームをタブ同士で取り合い、各タブのコマ数が 1/タブ数 に減っていた。
    また、ブラウザを開いていない間は処理も記録もされなかった。
    """
    global latest_raw_frame, trigger_register

    model = YOLO(MODEL_PATH)
    heatmap_generator = HeatmapGenerator()
    data_logger = DataLogger()

    prev_display_time = time.perf_counter()
    target_frame_ms = 33.3  # 約30FPSを想定

    try:
        while not stopping:
            if latest_raw_frame is None:
                await asyncio.sleep(0.005)
                continue

            frame_to_process = latest_raw_frame
            latest_raw_frame = None

            capture_time = time.perf_counter()

            # 推論は別スレッドで行い、その間も配信や API の応答を止めない
            annotated_frame, results = await asyncio.to_thread(
                process_frame, model, frame_to_process, heatmap_generator, data_logger,
                show_heatmap=show_heatmap_state,
            )

            if trigger_register:
                trigger_register = False
                print("\n📸 Webからスタッフ登録ボタンが押されました！")
                # 追跡中で最も大きく映っている人物を、track_id ごと登録する
                new_staff_id = await asyncio.to_thread(register_largest_as_staff, frame_to_process, results)
                if new_staff_id:
                    print(f"✅ 【登録完了】Webからスタッフ {new_staff_id} を登録しました！")
                    cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], annotated_frame.shape[0]), (0, 255, 0), -1)
                else:
                    print("⚠️ 人が映っていないか、小さすぎて登録できませんでした。")

            display_time = time.perf_counter()
            processing_ms = (display_time - capture_time) * 1000.0
            time_diff = display_time - prev_display_time
            actual_fps = 1.0 / time_diff if time_diff > 0 else 0.0
            prev_display_time = display_time
            lag_ms = max(0.0, processing_ms - target_frame_ms)

            if show_metrics_state:
                y = 30
                cv2.putText(annotated_frame, f"Persons: {len(results)}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                y += 40
                cv2.putText(annotated_frame, f"Process: {processing_ms:.1f} ms", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                y += 40
                cv2.putText(annotated_frame, f"FPS: {actual_fps:.1f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                y += 40
                cv2.putText(annotated_frame, f"Lag vs camera: {lag_ms:.1f} ms", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # JPEG への変換も 1 フレームにつき 1 回だけ（タブの数だけ繰り返さない）
            ok, buffer = cv2.imencode('.jpg', annotated_frame)
            if ok:
                _publish(buffer.tobytes())
    finally:
        print("💾 映像の処理を終了し、特徴量を保存します...")
        save_state()


def save_state():
    id_manager.save_features()
    bag_tracker.save()


async def stream_frames(request: Request):
    """1 つのタブに、処理済みの最新フレームを届け続ける（推論はしない）"""
    try:
        while not stopping:
            ready = frame_ready
            try:
                # 停止の指示とタブの切断に気づけるよう、0.5 秒ごとに区切って待つ
                await asyncio.wait_for(ready.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    break
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_jpeg + b'\r\n')
    finally:
        print("🔌 ブラウザとの通信が切断されました。")

@app.get("/video_feed")
async def video_feed(request: Request):
    return StreamingResponse(stream_frames(request), media_type="multipart/x-mixed-replace; boundary=frame")

# --- 接続先の表示 ---
# コンテナ内から見える IP・ポートは外（カメラPC）から使うものと違うため、
# 外から見た住所は起動時に環境変数 PUBLIC_URL で渡す（例: PUBLIC_URL=133.72.132.28:18011）
SERVER_PORT = int(os.environ.get("SERVER_PORT", "8000"))


def _public_base(value):
    """PUBLIC_URL（"host:port" / "http://host:port" / "ws://host:port" のどれでもよい）から host:port を取り出す"""
    value = value.strip().rstrip("/")
    for scheme in ("ws://", "wss://", "http://", "https://"):
        if value.startswith(scheme):
            value = value[len(scheme):]
    return value.split("/", 1)[0]


def _local_ips():
    """このマシン（コンテナ内ならコンテナ）の IP。外向きの経路に使われるものを1つ返す"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # 実際には送信しない。経路の決定に使うだけ
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def print_endpoints():
    public = os.environ.get("PUBLIC_URL", "")
    if public:
        base = _public_base(public)
        print(f"📡 カメラの接続先 (SERVER_URI): ws://{base}/ws/upload")
        print(f"🖥  ブラウザ:                  http://{base}/")
        return
    base = f"{_local_ips()}:{SERVER_PORT}"
    print(f"📡 カメラの接続先 (SERVER_URI): ws://{base}/ws/upload  ※このマシンから見た住所")
    print(f"🖥  ブラウザ:                  http://{base}/")
    if os.path.exists("/.dockerenv"):
        print("⚠️ Docker コンテナ内で動いています。上の住所は他のPCからは使えません。")
        print("   ホストのIPと公開ポートを PUBLIC_URL で渡すと、正しい接続先を表示します。")
        print("   例: docker exec -it -e PUBLIC_URL=<ホストIP>:<公開ポート> <コンテナ名> python server.py")


class Server(uvicorn.Server):
    """停止の指示を受けたら、配信・受信のループにも知らせる uvicorn サーバー

    1回目の Ctrl+C: ループを抜けて接続を閉じ、特徴量を保存して終了する（通常は1秒以内）
    2回目の Ctrl+C: 待たずに強制終了する（uvicorn の標準動作）
    """

    def handle_exit(self, sig, frame):
        global stopping
        if not stopping:
            print("\n🛑 停止の指示を受け取りました。接続を閉じて終了します...（もう一度 Ctrl+C で強制終了）")
        stopping = True
        super().handle_exit(sig, frame)


if __name__ == "__main__":
    print("🚀 Webサーバーを起動します...")
    print_endpoints()
    # 万一ループが抜けられなくても、5秒待ったら残りの処理を打ち切って終了する
    config = uvicorn.Config(app, host="0.0.0.0", port=SERVER_PORT, timeout_graceful_shutdown=5)
    try:
        Server(config).run()
    finally:
        # 強制終了（2回目の Ctrl+C）でもここは通るので、最後に必ず保存する
        save_state()
        print("✅ サーバーを終了しました。")