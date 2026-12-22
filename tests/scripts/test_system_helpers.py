"""Unit tests for shared TCP, RFB/VNC, input event, and HTTP hostfwd helpers."""

from __future__ import annotations

import hashlib
from http.client import HTTPConnection
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path

SYSTEM_TESTS_DIR = Path(__file__).resolve().parent.parent / "system"
if str(SYSTEM_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_TESTS_DIR))

from helpers import (  # noqa: E402
    PayloadHttpServer,
    parse_linux_input_events,
    pick_free_tcp_port,
    recv_exact,
    rfb38_connect,
    rfb_fetch_raw_rect,
    verify_tcp_hostfwd_roundtrip,
)


class _FakeConsole:
    """Minimal PtyConsole stand-in backed by a scripted command/output buffer."""

    def __init__(self, initial: str = "") -> None:
        self.output = initial
        self.sent_lines: list[str] = []

    def send_line(self, line: str) -> None:
        self.sent_lines.append(line)
        if "NC_STARTED" in line:
            tag = line.rsplit("_", 1)[1]
            self.output += f"\nNC_STARTED_{tag}\n# "
        elif line.startswith("wait; cat /tmp/hf_"):
            tag = line.removeprefix("wait; cat /tmp/hf_").removesuffix(".txt")
            self.output += f"HOST_MSG_{tag}\n# "

    def wait_for(self, marker: str, timeout: float, start_pos: int = 0) -> int:
        idx = self.output.find(marker, start_pos)
        if idx == -1:
            raise TimeoutError(f"Marker {marker!r} not found at/after {start_pos} in {self.output!r}")
        return idx + len(marker)


class SystemHelpersTest(unittest.TestCase):
    """Verify every exported helper in tests/system/helpers.py."""

    def test_pick_free_tcp_port_returns_bindable_ephemeral_port(self) -> None:
        port = pick_free_tcp_port()
        self.assertIsInstance(port, int)
        self.assertGreaterEqual(port, 1)
        self.assertLessEqual(port, 65535)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))

    def test_recv_exact_reassembles_chunks_and_raises_on_eof(self) -> None:
        left, right = socket.socketpair()
        try:
            def _send_fragmented() -> None:
                left.sendall(b"ab")
                left.sendall(b"cde")
                left.close()

            sender = threading.Thread(target=_send_fragmented, daemon=True)
            sender.start()
            self.assertEqual(recv_exact(right, 5), b"abcde")
            with self.assertRaises(EOFError):
                recv_exact(right, 1)
            sender.join(timeout=2.0)
        finally:
            left.close()
            right.close()

    def test_rfb38_connect_and_fetch_raw_rect(self) -> None:
        desktop_name = b"prism-mock"
        expected_pixels = bytes(
            [
                0xFF, 0x00, 0x00, 0xFF,  # (0, 0)
                0x00, 0xFF, 0x00, 0xFF,  # (1, 0)
                0x00, 0x00, 0xFF, 0xFF,  # (0, 1)
                0xFF, 0x00, 0xFF, 0xFF,  # (1, 1)
            ]
        )
        errors: list[BaseException] = []

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = int(listener.getsockname()[1])

            def _mock_rfb_server() -> None:
                try:
                    conn, _ = listener.accept()
                    with conn:
                        conn.settimeout(5.0)
                        conn.sendall(b"RFB 003.008\n")
                        client_ver = recv_exact(conn, 12)
                        assert client_ver == b"RFB 003.008\n"

                        conn.sendall(b"\x01\x01")  # 1 security type: None (1)
                        sec_choice = recv_exact(conn, 1)
                        assert sec_choice == b"\x01"
                        conn.sendall(struct.pack("!I", 0))  # SecurityResult: OK

                        client_init = recv_exact(conn, 1)
                        assert client_init == b"\x01"
                        pixel_format = b"\x00" * 16
                        conn.sendall(
                            struct.pack("!HH", 2, 2)
                            + pixel_format
                            + struct.pack("!I", len(desktop_name))
                            + desktop_name
                        )

                        req = recv_exact(conn, 10)
                        msg_type, incremental, x, y, w, h = struct.unpack("!BBHHHH", req)
                        assert (msg_type, incremental, x, y, w, h) == (3, 0, 0, 0, 2, 2)

                        conn.sendall(struct.pack("!BBH", 0, 0, 1))
                        conn.sendall(struct.pack("!HHHHi", 0, 0, 2, 2, 0))
                        conn.sendall(expected_pixels)
                except BaseException as exc:  # pragma: no cover - surfaced in assertion
                    errors.append(exc)

            thread = threading.Thread(target=_mock_rfb_server, daemon=True)
            thread.start()

            sock, fb_w, fb_h, name = rfb38_connect(port, timeout=5.0)
            try:
                self.assertEqual((fb_w, fb_h, name), (2, 2, "prism-mock"))
                rect = rfb_fetch_raw_rect(sock, 0, 0, 2, 2)
                self.assertEqual(rect, (0, 0, 2, 2, expected_pixels))
            finally:
                sock.close()
            thread.join(timeout=5.0)

        self.assertEqual(errors, [])

    def test_parse_linux_input_events_unpacks_records_and_ignores_tail(self) -> None:
        ev1 = struct.pack("<qqHHi", 10, 200, 1, 30, 1)
        ev2 = struct.pack("<qqHHi", 11, 400, 3, 0, 16384)
        trailing = b"\xDE\xAD\xBE\xEF\x01\x02\x03"
        hex_text = " ".join(f"{b:02x}" for b in (ev1 + ev2 + trailing))
        multiline = f"  {hex_text[:40]}\n{hex_text[40:]}\n"

        parsed = parse_linux_input_events(multiline)
        self.assertEqual(parsed, [(1, 30, 1), (3, 0, 16384)])

    def test_payload_http_server_serves_payload_and_404(self) -> None:
        payload = bytes(((i * 37 + 11) & 0xFF) for i in range(4096))
        expected_sha256 = hashlib.sha256(payload).hexdigest()

        with PayloadHttpServer(payload) as server:
            self.assertEqual(server.sha256, expected_sha256)
            self.assertGreaterEqual(server.port, 1)

            conn = HTTPConnection("127.0.0.1", server.port, timeout=5.0)
            try:
                conn.request("GET", "/payload")
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Content-Type"), "application/octet-stream")
                self.assertEqual(resp.getheader("Content-Length"), str(len(payload)))
                self.assertEqual(body, payload)

                conn.request("GET", "/missing")
                resp404 = conn.getresponse()
                resp404.read()
                self.assertEqual(resp404.status, 404)
            finally:
                conn.close()

    def test_verify_tcp_hostfwd_roundtrip_success_and_mismatch(self) -> None:
        def _run_roundtrip(reply_line: bytes, reply_prefix: str, guest_port: int) -> tuple[int, list[bytes], _FakeConsole]:
            received: list[bytes] = []
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                fwd_port = int(listener.getsockname()[1])

                def _mock_guest() -> None:
                    conn, _ = listener.accept()
                    with conn:
                        conn.settimeout(5.0)
                        chunks: list[bytes] = []
                        while True:
                            data = conn.recv(4096)
                            if not data:
                                break
                            chunks.append(data)
                        received.append(b"".join(chunks))
                        conn.sendall(reply_line)

                thread = threading.Thread(target=_mock_guest, daemon=True)
                thread.start()
                console = _FakeConsole("# ")
                try:
                    end_pos = verify_tcp_hostfwd_roundtrip(
                        console,
                        fwd_port,
                        start_pos=0,
                        tag="boot1",
                        reply_prefix=reply_prefix,
                        guest_port=guest_port,
                    )
                finally:
                    thread.join(timeout=5.0)
            return end_pos, received, console

        end_pos, received, console = _run_roundtrip(b"CUSTOM_REPLY_boot1\n", "CUSTOM_REPLY", 9123)
        self.assertEqual(end_pos, len(console.output))
        self.assertEqual(received, [b"HOST_MSG_boot1\n"])
        self.assertIn("nc -l -p 9123 ", console.sent_lines[0])
        self.assertIn("CUSTOM_REPLY_boot1", console.sent_lines[0])
        self.assertEqual(console.sent_lines[1], "wait; cat /tmp/hf_boot1.txt")

        with self.assertRaises(AssertionError):
            _run_roundtrip(b"WRONG_REPLY_boot1\n", "CUSTOM_REPLY", 9000)

    def test_gdb_helpers_rsp_roundtrip_and_tiny_elf_builders(self) -> None:
        import tempfile
        import gdb_helpers

        self.assertEqual(gdb_helpers.rsp_packet("?"), b"$?#3f")
        self.assertEqual(gdb_helpers.rsp_packet("OK"), b"$OK#9a")

        with tempfile.TemporaryDirectory() as td:
            a64_elf = gdb_helpers.build_tiny_aarch64_elf(Path(td) / "a64.elf")
            x86_elf = gdb_helpers.build_tiny_x86_64_elf(Path(td) / "x86.elf")
            a64_bytes = a64_elf.read_bytes()
            x86_bytes = x86_elf.read_bytes()
            self.assertEqual(a64_bytes[:4], b"\x7fELF")
            self.assertEqual(struct.unpack_from("<H", a64_bytes, 18)[0], 183)
            self.assertEqual(x86_bytes[:4], b"\x7fELF")
            self.assertEqual(struct.unpack_from("<H", x86_bytes, 18)[0], 62)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            seen: list[bytes] = []

            def _stub() -> None:
                conn, _ = srv.accept()
                with conn:
                    seen.append(conn.recv(64))
                    conn.sendall(b"+$T05#b9")
                    seen.append(conn.recv(16))

            t = threading.Thread(target=_stub, daemon=True)
            t.start()
            sock = gdb_helpers.connect_gdb_rsp(port, timeout=5.0)
            try:
                reply = gdb_helpers.rsp_cmd(sock, "?", timeout=5.0)
            finally:
                sock.close()
                t.join(timeout=5.0)
            self.assertEqual(reply, "T05")
            self.assertEqual(seen[0], b"$?#3f")
            self.assertEqual(seen[1], b"+")


if __name__ == "__main__":
    unittest.main()
