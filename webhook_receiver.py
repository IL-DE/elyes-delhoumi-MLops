"""Récepteur de webhook GitHub : lance un déploiement Prefect à chaque push."""

import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from prefect.deployments import run_deployment

app = FastAPI(title="Webhook GitHub vers Prefect")

# Déploiement lancé à chaque push (le flow all commence par git pull)
DEPLOYMENT_NAME = "all/ml-pipeline-all"


def signature_valide(body: bytes, signature: str, secret: str) -> bool:
    """Vérifie la signature HMAC-SHA256 envoyée par GitHub."""
    attendue = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attendue, signature)


@app.get("/")
def sante():
    return {"status": "ok"}


@app.post("/webhook")
async def webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str = Header(default=""),
):
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(status_code=500, detail="Secret non configuré")

    body = await request.body()
    if not signature_valide(body, x_hub_signature_256, secret):
        raise HTTPException(status_code=401, detail="Signature invalide")

    if x_github_event == "ping":
        return {"message": "pong"}
    if x_github_event != "push":
        return {"ignored": x_github_event}

    payload = await request.json()
    if payload.get("ref") != "refs/heads/main":
        return {"ignored": payload.get("ref")}

    flow_run = await run_in_threadpool(run_deployment, name=DEPLOYMENT_NAME, timeout=0)
    return {"triggered": DEPLOYMENT_NAME, "flow_run_id": str(flow_run.id)}
