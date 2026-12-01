"""Check the Python endpoints that the YunHAI voice gateway consumes."""

import argparse
import json
import os
import sys
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("ASSISTANT_AGENT_SERVER_PORT", "8088")))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    client = build_opener(ProxyHandler({}))
    headers = {"X-Assistant-User": os.getenv("ASSISTANT_AGENT_USER", "local-developer")}

    def get(path):
        request = Request(f"http://127.0.0.1:{args.port}{path}", headers=headers)
        with client.open(request, timeout=10) as response:
            return json.load(response)

    try:
        capabilities = get("/qwen-audio/capabilities")
        snapshot = get("/qwen-audio/visual-memory/snapshot")
        if not isinstance(capabilities, dict) or "search_tool" not in capabilities:
            raise ValueError("unexpected capabilities response")
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("texts"), list):
            raise ValueError("unexpected visual snapshot response")
    except (URLError, OSError, ValueError) as exc:
        print(f"Assistant connection failed: {exc}", file=sys.stderr)
        return 1
    print("Assistant ready. Search tool:", "configured" if capabilities["search_tool"] else "off")
    print("Visual memory:", snapshot.get("status", "available"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
