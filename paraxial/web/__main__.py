import argparse
import socket

import uvicorn

from .server import create_app

PORT = 8321


def network_address() -> str:
    """This Mac's address on the local network. Connecting a UDP socket picks the route and sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="paraxial.web")
    parser.add_argument("--lan", action="store_true", help="let other devices on your network use it (there is no password)")
    lan = parser.parse_args().lan
    address = network_address() if lan else "127.0.0.1"
    print(f"Open http://{address}:{PORT}", flush=True)
    uvicorn.run(create_app(hosts=[address]), host="0.0.0.0" if lan else address, port=PORT,
                log_level="warning", timeout_graceful_shutdown=2)
