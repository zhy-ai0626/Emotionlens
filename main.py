"""EmotionLens — 启动入口

    python main.py              # 只在本机 + 局域网访问（默认）
    python main.py --share      # 另外开 localtunnel 公网地址（需要 Node.js / npx）

公网地址没有任何登录或鉴权，拿到链接的人都能连上，所以默认不开。
"""
import argparse
import subprocess
import sys
import re
import time
import socket
import threading

import uvicorn
import webbrowser
from threading import Timer

def get_lan_ip() -> str | None:
    """获取本机局域网 IP，失败返回 None。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(2)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        candidates = socket.gethostbyname_ex(hostname)[2]
        for ip in candidates:
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                return ip
    except Exception:
        pass
    return None

def _try_start_tunnel(port: int = 8000, timeout: float = 15.0) -> tuple[str | None, subprocess.Popen | None]:
    """启动 localtunnel，返回 (public_url, process)。"""
    print("[tunnel] Starting localtunnel via npx …")
    
    try:
        proc = subprocess.Popen(
            ["npx", "-y", "localtunnel", "--port", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except Exception as e:
        print(f"[tunnel] Failed to start localtunnel: {e}")
        return None, None

    url_pattern = re.compile(r"https://[a-zA-Z0-9\-]+\.loca\.lt")
    captured_url = [None]

    def reader():
        try:
            for line in proc.stdout:
                line_stripped = line.strip()
                if line_stripped:
                    print(f"  [lt] {line_stripped}")
                m = url_pattern.search(line)
                if m and captured_url[0] is None:
                    captured_url[0] = m.group(0)
        except Exception:
            pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    deadline = time.time() + timeout
    while captured_url[0] is None and time.time() < deadline and proc.poll() is None:
        time.sleep(0.3)

    if captured_url[0]:
        print(f"[tunnel] Public URL ready: {captured_url[0]}")
        return captured_url[0], proc
    else:
        print("[tunnel] Timed out waiting for localtunnel URL")
        return None, proc


def _print_urls(local_port: int, lan_ip: str | None, public_url: str | None,
                share_requested: bool = False):
    """在终端打印醒目的访问地址信息。"""
    lines = []
    lines.append("┌" + "─" * 55 + "┐")
    title = "  EmotionLens — Access URLs"
    lines.append(f"│{title:<55}│")
    lines.append("│" + " " * 55 + "│")

    local = f"  Local:   http://localhost:{local_port}"
    lines.append(f"│{local:<55}│")

    if lan_ip:
        lan = f"  LAN:     http://{lan_ip}:{local_port}"
        lines.append(f"│{lan:<55}│")
        lines.append(f"│{'  (LAN 用户需先在浏览器添加摄像头白名单)':<55}│")

    lines.append("│" + " " * 55 + "│")
    if public_url:
        pub = f"  Public:  {public_url}"
        lines.append(f"│{pub:<55}│")
        share = "  ⚠ 无鉴权：拿到链接的人都能访问，用完请 Ctrl+C"
        lines.append(f"│{share:<55}│")
    elif share_requested:
        no_pub = "  Public:  (启动失败 — 检查 Node.js / npx)"
        lines.append(f"│{no_pub:<55}│")
    else:
        no_pub = "  Public:  (未开启；需要时加 --share)"
        lines.append(f"│{no_pub:<55}│")

    lines.append("└" + "─" * 55 + "┘")
    print("\n" + "\n".join(lines) + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description="EmotionLens launcher")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--share", action="store_true",
                    help="also open a public localtunnel URL (no auth — anyone "
                         "with the link can connect)")
    ap.add_argument("--no-browser", action="store_true",
                    help="don't open the browser automatically")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    PORT = args.port

    # ─── 0. 打印启动横幅 ───
    print("\n  ⚡ EmotionLens — Starting …\n")

    # ─── 1. 获取 LAN IP ───
    lan_ip = get_lan_ip()
    if lan_ip:
        print(f"[info] LAN IP: {lan_ip}")
    else:
        print("[info] Could not determine LAN IP")

    # ─── 2. 公网隧道：只有 --share 才启动 ───
    public_url, tunnel_proc = None, None
    if args.share:
        print("[tunnel] --share: the public URL has NO authentication.")
        public_url, tunnel_proc = _try_start_tunnel(PORT, timeout=15.0)

    # ─── 3. 打印访问地址 ───
    _print_urls(PORT, lan_ip, public_url, share_requested=args.share)

    # ─── 4. 自动打开浏览器 ───
    if not args.no_browser:
        Timer(1.5, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()

    # ─── 5. 启动 uvicorn ───
    print(f"[server] Starting uvicorn on 0.0.0.0:{PORT} …\n")
    try:
        uvicorn.run("backend.server:app", host="0.0.0.0", port=PORT, reload=False)
    finally:
        # 退出时清理 tunnel 进程
        if tunnel_proc and tunnel_proc.poll() is None:
            print("[tunnel] Shutting down …")
            tunnel_proc.terminate()
            tunnel_proc.wait(timeout=5)
