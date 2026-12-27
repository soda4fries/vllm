# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serialize the single-process c1 server through the final streaming response."""

import asyncio
import json


class SingleRequest:
    def __init__(self, app):
        self.app = app
        self.lock = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        async with self.lock:
            if scope["path"].rstrip("/") not in (
                "/v1/completions",
                "/v1/chat/completions",
            ):
                return await self.app(scope, receive, send)
            body = bytearray()
            while True:
                msg = await receive()
                if msg["type"] == "http.disconnect":
                    return
                body.extend(msg.get("body", b""))
                if not msg.get("more_body"):
                    break
            try:
                data = json.loads(body)
            except ValueError:
                data = None
            if not isinstance(data, dict) or not self.single(data):
                await send(
                    {"type": "http.response.start", "status": 400, "headers": []}
                )
                await send(
                    {"type": "http.response.body", "body": b"Expected one request"}
                )
                return
            pending = True

            async def replay():
                nonlocal pending
                if pending:
                    pending = False
                    return {
                        "type": "http.request",
                        "body": bytes(body),
                        "more_body": False,
                    }
                return await receive()

            return await self.app(scope, replay, send)

    @staticmethod
    def single(data):
        if any(data.get(k) not in (None, 1) for k in ("n", "best_of")):
            return False
        if data.get("use_beam_search") or data.get("prompt_embeds") is not None:
            return False
        prompt = data.get("prompt")
        return not isinstance(prompt, list) or all(type(x) is int for x in prompt)
