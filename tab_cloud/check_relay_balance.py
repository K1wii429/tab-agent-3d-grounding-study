"""查中转站的余额/用量（兼容 new-api / one-api 的常见端点）"""
import json
import os
import urllib.error
import urllib.request

BASE = "https://tokendance.space"
KEY = os.environ["RELAY_KEY"].strip()
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

paths = [
    "/v1/dashboard/billing/subscription",
    "/dashboard/billing/subscription",
    "/v1/dashboard/billing/usage?start_date=2026-11-01&end_date=2026-11-04",
    "/dashboard/billing/usage?start_date=2026-11-01&end_date=2026-11-04",
    "/api/user/self",
    "/v1/me",
]

for p in paths:
    req = urllib.request.Request(BASE + p, headers=H)
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            body = r.read().decode("utf-8", "replace")
        print(f"[200] {p}\n      {body[:400]}\n")
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:160]
        print(f"[{e.code}] {p}  {msg}\n")
    except Exception as e:
        print(f"[ERR] {p}  {type(e).__name__}\n")
