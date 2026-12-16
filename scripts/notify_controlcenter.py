"""ControlCenter HMAC-SHA256 Push Webhook Bildirim Betiği.

GitHub Actions iş akışlarının (daily_forecast.yml, retrain.yml) tamamlandığında
ControlCenter (`/api/v1/webhooks/github-action`) ucuna imzalı bildirim gönderir,
Dead-Man's Switch heartbeat sayacını sıfırlar ve `data/system_health.json`
özet metriklerini iletir.

Gerekli GitHub Secrets (tanımlı değilse sessizce atlar, workflow'u bozmaz):
  - CONTROLCENTER_WEBHOOK_URL    (örn: https://<domain>/api/v1/webhooks/github-action)
  - CONTROLCENTER_WEBHOOK_SECRET (ControlCenter .env içindeki WEBHOOK_HMAC_SECRET)
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


def compute_signature(raw_body: bytes, secret: str) -> str:
    """ControlCenter `X-ControlCenter-Signature` başlığı için HMAC-SHA256 üretir."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def load_health_metrics(health_file: str | None) -> dict[str, Any]:
    """`data/system_health.json` dosyasından kompakt özet metrikleri çıkarır."""
    if not health_file or not os.path.exists(health_file):
        return {}
    try:
        with open(health_file, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {}
        return {
            "health_status": data.get("status"),
            "dependencies": data.get("dependencies", {}),
            "failing_components": data.get("failing_components", []),
            "degraded_components": data.get("degraded_components", []),
            "summary": data.get("summary", {}),
            "kpis": data.get("metrics", {}),
        }
    except Exception:
        return {}


def build_payload(
    *,
    project_id: str,
    workflow: str,
    conclusion: str,
    heartbeat_id: str | None = None,
    run_id: str | None = None,
    branch: str | None = None,
    repo: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """ControlCenter `GitHubActionWebhookPayload` şemasına birebir uyumlu gövde oluşturur."""
    normalized_conclusion = conclusion.strip().lower()
    if normalized_conclusion not in {"success", "failure", "cancelled", "timed_out"}:
        normalized_conclusion = "failure" if "fail" in normalized_conclusion else "cancelled"

    html_url = f"https://github.com/{repo}/actions/runs/{run_id}" if repo and run_id else None
    payload: dict[str, Any] = {
        "project_id": project_id,
        "workflow": workflow,
        "run_id": run_id,
        "branch": branch,
        "conclusion": normalized_conclusion,
        "heartbeat_id": heartbeat_id or None,
        "html_url": html_url,
        "metrics": metrics or {},
    }
    return payload


def send_webhook(
    *,
    url: str,
    secret: str,
    payload: dict[str, Any],
    timeout: float = 10.0,
) -> tuple[int, str]:
    """İmzalı JSON POST isteğini ControlCenter ucuna iletir."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = compute_signature(raw, secret)
    req = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "X-ControlCenter-Signature": sig,
            "User-Agent": "BIST-Trend-Forecaster-Webhook/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description="ControlCenter HMAC-SHA256 webhook bildirici")
    parser.add_argument("--project-id", default="bist-trend-forecaster")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--conclusion", required=True)
    parser.add_argument("--heartbeat-id", default=None)
    parser.add_argument("--health-file", default="data/system_health.json")
    parser.add_argument("--strict", action="store_true", help="İletim hatasında exit 1 döndür")
    args = parser.parse_args()

    url = os.getenv("CONTROLCENTER_WEBHOOK_URL", "").strip()
    secret = os.getenv("CONTROLCENTER_WEBHOOK_SECRET", "").strip()
    if not url or not secret:
        print("ControlCenter webhook secrets tanımlı değil; bildirim atlandı.")
        return

    payload = build_payload(
        project_id=args.project_id,
        workflow=args.workflow,
        conclusion=args.conclusion,
        heartbeat_id=args.heartbeat_id,
        run_id=os.getenv("GITHUB_RUN_ID"),
        branch=os.getenv("GITHUB_REF_NAME"),
        repo=os.getenv("GITHUB_REPOSITORY"),
        metrics=load_health_metrics(args.health_file),
    )

    try:
        status_code, body = send_webhook(url=url, secret=secret, payload=payload)
        print(f"ControlCenter webhook gönderildi: HTTP {status_code} ({body[:160]})")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"ControlCenter webhook uyarısı (ulaşılamadı): {exc}", file=sys.stderr)
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
