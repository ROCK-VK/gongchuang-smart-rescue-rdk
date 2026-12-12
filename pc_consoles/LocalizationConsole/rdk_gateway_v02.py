#!/usr/bin/env python3
"""TCP:8768 <-> RDK UART gateway for the v0.9.1 wire protocol.

It reassembles the TCP byte stream by fixed frame lengths, then forwards each
valid frame unchanged. Payloads are never decoded or rewritten.
"""

from __future__ import annotations

import argparse
import queue
import signal
import socket
import sys
import threading
import time

try:
    import serial
except ImportError:
    serial = None

from rdk_session_log import BootSessionLogger


HOST_FRAME_LENGTHS = {
    0x10: 5, 0x11: 11, 0x12: 17, 0x13: 8, 0x14: 5,
    0x15: 21, 0x16: 10, 0x17: 11, 0x18: 18, 0x19: 6,
}


class RdkUartGateway:
    def __init__(self, port: str = "/dev/ttyS1", baud: int = 115200, tcp_port: int = 8768,
                 logger: BootSessionLogger | None = None):
        self.port = port
        self.baud = baud
        self.tcp_port = tcp_port
        self.running = False
        self.logger = logger or BootSessionLogger()

        self.ser: serial.Serial | None = None
        self.server_sock: socket.socket | None = None
        self.clients: list[socket.socket] = []
        self.client_tx_queues: dict[socket.socket, queue.Queue[bytes]] = {}
        self.lock = threading.Lock()
        self.serial_write_lock = threading.Lock()
        self.threads: list[threading.Thread] = []

    def _handle_signal(self, signum, _frame) -> None:
        self.logger.log_event("PROCESS_SIGNAL", f"signal={signum}; graceful shutdown requested")
        self.running = False

    def start(self) -> None:
        self.running = True
        self.logger.log_event("GATEWAY_START", f"port={self.port}; baud={self.baud}; tcp_port={self.tcp_port}")
        for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
            if sig is not None:
                try:
                    signal.signal(sig, self._handle_signal)
                except (ValueError, OSError):
                    pass

        # 1. Open Serial
        if serial is None:
            self.logger.log_event("STARTUP_ERROR", "pyserial is required but unavailable")
            print("Error: pyserial is required. Install via: pip3 install pyserial")
            self.stop()
            sys.exit(1)

        print(f"Opening Serial {self.port} at {self.baud} 8N1...")
        try:
            self.ser = serial.Serial(
                self.port,
                self.baud,
                timeout=0.02,
                write_timeout=0.1,
            )
            print(f"Serial port {self.port} opened successfully.")
            self.logger.log_event("SERIAL_OPEN", f"port={self.port}; baud={self.baud}; result=success")
        except Exception as exc:
            print(f"Failed to open serial port {self.port}: {exc}")
            print("Continuing in TCP-only simulation/standby mode...")
            self.logger.log_event("SERIAL_OPEN", f"port={self.port}; result=failed; error={exc!r}")

        # 2. Open TCP Server
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.server_sock.bind(("0.0.0.0", self.tcp_port))
            self.server_sock.listen(5)
        except OSError as exc:
            self.logger.log_event("TCP_LISTEN_ERROR", f"port={self.tcp_port}; error={exc!r}")
            self.stop()
            raise
        print(f"TCP Gateway listening on 0.0.0.0:{self.tcp_port} ...")
        self.logger.log_event("TCP_LISTEN", f"address=0.0.0.0:{self.tcp_port}; result=success")

        # Start thread for accepting clients
        t_accept = threading.Thread(target=self._accept_loop, daemon=True)
        self.threads.append(t_accept)
        t_accept.start()

        # Start serial to TCP forwarding thread
        t_uart_rx = threading.Thread(target=self._uart_to_tcp_loop, daemon=True)
        self.threads.append(t_uart_rx)
        t_uart_rx.start()

        print("RDK binary protocol gateway is now RUNNING. Press Ctrl+C to exit.")
        try:
            while self.running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\nShutting down gateway...")
        finally:
            self.stop()

    def stop(self) -> None:
        self.running = False
        self.logger.log_event("GATEWAY_STOP", "closing TCP clients and UART")
        with self.lock:
            clients = tuple(self.clients)
            self.clients.clear()
            self.client_tx_queues.clear()
        for c in clients:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass

        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass

        for thread in tuple(self.threads):
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join(timeout=0.5)
        if self.ser:
            try:
                with self.serial_write_lock:
                    self.ser.close()
            except Exception:
                pass
        print("Gateway stopped.")
        self.logger.close()

    def _accept_loop(self) -> None:
        while self.running and self.server_sock:
            try:
                client_sock, addr = self.server_sock.accept()
                client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"[Client Connected] {addr}")
                outbound: queue.Queue[bytes] = queue.Queue()
                with self.lock:
                    self.clients.append(client_sock)
                    self.client_tx_queues[client_sock] = outbound
                # Isolate TCP reads and writes so a slow PC cannot stall UART RX.
                t = threading.Thread(target=self._client_reader_loop, args=(client_sock, addr), daemon=True)
                self.threads.append(t)
                t.start()
                t = threading.Thread(
                    target=self._client_writer_loop,
                    args=(client_sock, addr, outbound),
                    daemon=True,
                )
                self.threads.append(t)
                t.start()
                self.logger.log_event("CLIENT_CONNECTED", f"peer={addr[0]}:{addr[1]}")
            except Exception as exc:
                if self.running:
                    self.logger.log_event("TCP_ACCEPT_ERROR", repr(exc))
                break

    def _client_reader_loop(self, client_sock: socket.socket, addr) -> None:
        """Reassemble each TCP byte stream and serialize complete frames to UART."""
        peer = f"{addr[0]}:{addr[1]}"
        stream_key = f"tcp:{peer}"
        rx_buffer = bytearray()
        while self.running:
            try:
                data = client_sock.recv(256)
                if not data:
                    break
                self.logger.log_transfer("TCP->UART", data, peer, stream_key)
                frames = self._extract_host_frames(rx_buffer, data, peer)
                for frame_data in frames:
                    if self.ser and self.ser.is_open:
                        with self.serial_write_lock:
                            if not self.ser or not self.ser.is_open:
                                raise ConnectionError("UART closed while forwarding command")
                            view = memoryview(frame_data)
                            while view:
                                written = self.ser.write(view)
                                if not written:
                                    raise TimeoutError("UART write made no progress")
                                view = view[written:]
                    else:
                        self.logger.log_event(
                            "UART_UNAVAILABLE",
                            f"complete command frame from peer={peer} was not forwarded",
                        )
            except Exception as exc:
                self.logger.log_event("TCP_TO_UART_ERROR", f"peer={peer}; error={exc!r}")
                break

        if rx_buffer:
            self.logger.log_event(
                "TCP_INCOMPLETE_FRAME",
                f"peer={peer}; buffered_bytes={len(rx_buffer)} discarded_on_disconnect",
            )
        print(f"[Client Disconnected] {addr}")
        self.logger.log_event("CLIENT_DISCONNECTED", f"peer={peer}")
        self.logger.forget_stream(stream_key)
        self._remove_client(client_sock)

    def _extract_host_frames(self, buffer: bytearray, chunk: bytes, peer: str) -> list[bytes]:
        """Split TCP fragments/coalesced data without changing valid frame bytes."""
        buffer.extend(chunk)
        frames: list[bytes] = []
        while buffer:
            if len(buffer) < 2:
                break
            header_at = buffer.find(b"\xaa\x55")
            if header_at < 0:
                keep = b"\xaa" if buffer[-1] == 0xAA else b""
                discarded = len(buffer) - len(keep)
                if discarded:
                    self.logger.log_event(
                        "TCP_FRAME_RESYNC",
                        f"peer={peer}; discarded={discarded} bytes before AA55 header",
                    )
                buffer[:] = keep
                break
            if header_at:
                del buffer[:header_at]
                self.logger.log_event(
                    "TCP_FRAME_RESYNC",
                    f"peer={peer}; discarded={header_at} bytes before AA55 header",
                )
            if len(buffer) < 3:
                break
            expected = HOST_FRAME_LENGTHS.get(buffer[2])
            if expected is None:
                bad_type = buffer[2]
                del buffer[0]
                self.logger.log_event(
                    "TCP_FRAME_RESYNC",
                    f"peer={peer}; unknown TYPE=0x{bad_type:02X}",
                )
                continue
            if len(buffer) < expected:
                break
            if buffer[expected - 1] != 0x0D:
                bad_type = buffer[2]
                del buffer[0]
                self.logger.log_event(
                    "TCP_FRAME_RESYNC",
                    f"peer={peer}; invalid tail for TYPE=0x{bad_type:02X}",
                )
                continue
            frames.append(bytes(buffer[:expected]))
            del buffer[:expected]
        return frames

    def _remove_client(self, client_sock: socket.socket) -> None:
        with self.lock:
            if client_sock in self.clients:
                self.clients.remove(client_sock)
            self.client_tx_queues.pop(client_sock, None)
        try:
            client_sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            client_sock.close()
        except Exception:
            pass

    def _client_writer_loop(self, client_sock: socket.socket, addr, outbound: queue.Queue[bytes]) -> None:
        """Write UART bytes to one TCP client without blocking the UART reader."""
        peer = f"{addr[0]}:{addr[1]}"
        while self.running:
            with self.lock:
                if self.client_tx_queues.get(client_sock) is not outbound:
                    return
            try:
                chunk = outbound.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                client_sock.sendall(chunk)
            except Exception as exc:
                self.logger.log_event("TCP_BROADCAST_ERROR", f"peer={peer}; error={exc!r}")
                self._remove_client(client_sock)
                return

    def _uart_to_tcp_loop(self) -> None:
        """Read telemetry frames from STM32 and broadcast immediately to all PC clients."""
        while self.running:
            if not self.ser or not self.ser.is_open:
                time.sleep(0.5)
                continue

            try:
                chunk = self.ser.read(128)
                if not chunk:
                    continue

                with self.lock:
                    recipients = tuple(self.client_tx_queues.items())
                    client_count = len(recipients)
                self.logger.log_transfer("UART->TCP", chunk, f"clients={client_count}", "uart-rx")

                # Queue the unchanged UART stream per client; never wait for
                # a TCP receiver while the serial RX loop is servicing frames.
                for _, outbound in recipients:
                    outbound.put_nowait(chunk)
            except Exception as exc:
                self.logger.log_event("UART_READ_ERROR", repr(exc))
                time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description="RDK X5 - STM32 v0.9.1-compatible byte-stream gateway")
    parser.add_argument("--port", default="/dev/ttyS1", help="RDK serial device connected to STM32 UART5 (default: /dev/ttyS1)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--tcp-port", type=int, default=8768, help="Binary control TCP port (default: 8768)")
    parser.add_argument("--log-dir", default="/userdata/rdk_uart5_gateway/logs",
                        help="Markdown boot-session log directory")
    args = parser.parse_args()

    logger = BootSessionLogger(log_dir=args.log_dir, max_sessions=10)
    gw = RdkUartGateway(port=args.port, baud=args.baud, tcp_port=args.tcp_port, logger=logger)
    gw.start()


if __name__ == "__main__":
    main()
