"""Shared TCP, RFB/VNC, Linux input event, and HTTP hostfwd helpers for system tests."""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import struct
import threading
import time
from typing import Any


def pick_free_tcp_port() -> int:
    """Bind an ephemeral IPv4 loopback TCP socket and return its assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly `n` bytes from `sock`, raising `EOFError` on premature close."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"VNC socket closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def rfb38_connect(port: int, timeout: float = 10.0) -> tuple[socket.socket, int, int, str]:
    """Perform an RFB 3.8 handshake (Security None, shared=1) with `127.0.0.1:port`."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        banner = recv_exact(sock, 12)
        assert banner == b"RFB 003.008\n", f"Unexpected RFB banner: {banner!r}"
        sock.sendall(b"RFB 003.008\n")

        n_sec = recv_exact(sock, 1)[0]
        sec_types = recv_exact(sock, n_sec)
        assert 1 in sec_types, f"RFB security type None (1) not offered: {sec_types!r}"
        sock.sendall(b"\x01")
        sec_res = struct.unpack("!I", recv_exact(sock, 4))[0]
        assert sec_res == 0, f"RFB SecurityResult failed: {sec_res}"

        sock.sendall(b"\x01")  # ClientInit(shared=1)
        init_hdr = recv_exact(sock, 24)
        fb_w, fb_h = struct.unpack("!HH", init_hdr[:4])
        name_len = struct.unpack("!I", init_hdr[20:24])[0]
        name = recv_exact(sock, name_len).decode("utf-8", errors="replace")
        return sock, fb_w, fb_h, name
    except BaseException:
        sock.close()
        raise


def rfb_fetch_raw_rect(
    sock: socket.socket, x: int, y: int, w: int, h: int
) -> tuple[int, int, int, int, bytes]:
    """Request a non-incremental RFB FramebufferUpdate and return the raw BGRX rect."""
    sock.sendall(struct.pack("!BBHHHH", 3, 0, x, y, w, h))  # non-incremental
    msg_type, _pad, n_rects = struct.unpack("!BBH", recv_exact(sock, 4))
    assert msg_type == 0 and n_rects >= 1
    rx = ry = rw = rh = 0
    pixels = b""
    for _ in range(n_rects):
        rx, ry, rw, rh, enc = struct.unpack("!HHHHi", recv_exact(sock, 12))
        if enc == 0:  # Raw 32-bpp BGRX
            pixels = recv_exact(sock, rw * rh * 4)
    return rx, ry, rw, rh, pixels


def parse_linux_input_events(hex_text: str) -> list[tuple[int, int, int]]:
    """Decode whitespace-separated hex dumps of 24-byte `struct input_event` records."""
    raw = bytes.fromhex("".join(hex_text.split()))
    events: list[tuple[int, int, int]] = []
    for off in range(0, len(raw) - (len(raw) % 24), 24):
        _sec, _usec, ev_type, ev_code, ev_val = struct.unpack_from("<qqHHi", raw, off)
        events.append((ev_type, ev_code, ev_val))
    return events


class PayloadHttpServer:
    """Context-managed loopback HTTP server serving fixed `payload` bytes at `/payload`."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.sha256 = hashlib.sha256(payload).hexdigest()
        self.port = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PayloadHttpServer":
        payload = self.payload

        class _PayloadHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/payload":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _PayloadHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._server = server
        self._thread = thread
        self.port = int(server.server_address[1])
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def verify_tcp_hostfwd_roundtrip(
    console: Any,
    fwd_port: int,
    start_pos: int,
    tag: str,
    reply_prefix: str = "GUEST_REPLY",
    guest_port: int = 9000,
) -> int:
    """Verify inbound TCP hostfwd from `127.0.0.1:fwd_port` to guest `guest_port`."""
    host_msg = f"HOST_MSG_{tag}\n"
    expected_reply = f"{reply_prefix}_{tag}\n"

    console.send_line(
        f"nc -l -p {guest_port} -e /bin/sh -c "
        f"\"cat > /tmp/hf_{tag}.txt; printf '{reply_prefix}_{tag}\\n'\" < /dev/null & "
        f"echo NC_STARTED''_{tag}"
    )
    cur = console.wait_for(f"\nNC_STARTED_{tag}\n", timeout=15.0, start_pos=start_pos)
    cur = console.wait_for("# ", timeout=10.0, start_pos=cur)
    time.sleep(0.25)

    with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as sock:
        sock.settimeout(5.0)
        sock.sendall(host_msg.encode())
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    reply = b"".join(chunks).decode("utf-8", errors="replace")
    assert expected_reply in reply, f"Unexpected hostfwd reply: {reply!r}"

    chk_start = cur
    console.send_line(f"wait; cat /tmp/hf_{tag}.txt")
    cur = console.wait_for(host_msg, timeout=15.0, start_pos=chk_start)
    return int(console.wait_for("# ", timeout=10.0, start_pos=cur))
