"""Launch the local video retrieval viewer."""
import argparse
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

import uvicorn
from taekwondo.webapp import create_app


def run_viewer(results="results/search", media_root=".", port=8000, open_browser=False):
    if not 1 <= port <= 65535:
        print("포트 번호는 1~65535 범위여야 한다.", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            print(f"검색 화면을 열 수 없다. 포트 {port}가 사용 중이거나 접근할 수 없다.\n"
                  f"기존 실행 창을 닫거나 --port {port + 1 if port < 65535 else 8000}로 다시 실행한다.\n{exc}",
                  file=sys.stderr)
            return 1
        app = create_app(Path(results), Path(media_root))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port))

        def announce_when_ready():
            deadline = time.monotonic() + 15
            while not server.started and not server.should_exit and time.monotonic() < deadline:
                time.sleep(.05)
            if server.started:
                print(f"검색 화면: {url}\n이 창을 닫거나 Ctrl+C를 누르면 서버가 종료된다.", flush=True)
                if open_browser:
                    webbrowser.open(url)

        threading.Thread(target=announce_when_ready, daemon=True).start()
        server.run(sockets=[listener])
    return 0


def main():
    parser = argparse.ArgumentParser(description="태권도 동작 검색 화면 실행")
    parser.add_argument("--results", default="results/search")
    parser.add_argument("--media-root", default=".", help="영상과 키포인트 파일을 포함한 폴더")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open-browser", action="store_true", help="서버가 준비되면 기본 브라우저를 연다.")
    args = parser.parse_args()
    return run_viewer(args.results, args.media_root, args.port, args.open_browser)


if __name__ == "__main__":
    raise SystemExit(main())
