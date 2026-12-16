#!/usr/bin/env python3
import argparse, json, urllib.request

def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def post_json(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode("utf-8")
        return json.loads(body) if body.strip() else None

def main():
    ap = argparse.ArgumentParser(description="Set llama.cpp LoRA scales by path substring.")
    ap.add_argument("--server", required=True)
    ap.add_argument(
        "--set", action="append", default=[],
        help="substring=scale, repeatable; unspecified adapters are set to 0"
    )
    args = ap.parse_args()

    wanted = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"bad --set {item!r}; expected substring=scale")
        key, val = item.rsplit("=", 1)
        wanted[key] = float(val)

    base = args.server.rstrip("/")
    adapters = get_json(base + "/lora-adapters")
    payload = []

    print("Loaded adapters:")
    for a in adapters:
        path = a["path"]
        matches = [(k,v) for k,v in wanted.items() if k.lower() in path.lower()]
        if len(matches) > 1:
            raise SystemExit(f"ambiguous selectors for {path}: {matches}")
        scale = matches[0][1] if matches else 0.0
        payload.append({"id": a["id"], "scale": scale})
        print(f"  id={a['id']:>2} scale={scale:>8g}  {path}")

    for selector in wanted:
        if not any(selector.lower() in a["path"].lower() for a in adapters):
            raise SystemExit(f"selector matched no adapter: {selector}")

    post_json(base + "/lora-adapters", payload)
    print("\nAfter update:")
    print(json.dumps(get_json(base + "/lora-adapters"), indent=2))

if __name__ == "__main__":
    main()