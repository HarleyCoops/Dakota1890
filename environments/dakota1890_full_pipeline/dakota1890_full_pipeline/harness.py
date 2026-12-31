"""In-process async HTTP + MCP harness for high-throughput Dakota 1890 RL & eval rollouts."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import json
from typing import Any, Literal
import weakref

import httpx

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import ModdedChatCompletion, message_to_wire
from verifiers.v1.errors import MODEL_TRANSPORT_ERROR_EXIT_CODE
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.utils.compaction import bound_tool_message
from verifiers.v1.harnesses.utils.mcp import call_mcp, connect_mcp
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

_LOOP_HTTP_CLIENTS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, httpx.AsyncClient
] = weakref.WeakKeyDictionary()


def _shared_http_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _LOOP_HTTP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=2048,
                max_keepalive_connections=512,
            ),
            timeout=httpx.Timeout(300.0, connect=10.0),
        )
        _LOOP_HTTP_CLIENTS[loop] = client
    return client


def _is_expected_stop_response(status_code: int, body_text: str) -> bool:
    if status_code == 409:
        return True
    if status_code == 400:
        lower = body_text.lower()
        if (
            "rollout stopped" in lower
            or "rollout concluded" in lower
            or "context length" in lower
            or "maximum context" in lower
            or "too many tokens" in lower
        ):
            return True
    return False


class DakotaInProcessHarnessConfig(HarnessConfig):
    id: str = "dakota1890-full-pipeline"
    dialect: Literal["chat_completions"] = "chat_completions"


class DakotaInProcessHarness(Harness[DakotaInProcessHarnessConfig]):
    """Drives `/chat/completions` and MCP `lookup_entry` directly in-process over async HTTP.

    Eliminates per-rollout `uv` Python subprocess spawning and disk staging so thousands of
    concurrent rollouts saturate 8x H100 vLLM inference from a single CPU env-server pod.
    """

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_MEMORY_RESTORE = False
    SUPPORTS_TOOL_INTERCEPTION = True
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def _post_chat_completion(
        self,
        http: httpx.AsyncClient,
        url: str,
        secret: str,
        payload: dict[str, Any],
    ) -> httpx.Response:
        last_err: Exception | None = None
        for attempt in range(3):
            headers = {
                "Authorization": f"Bearer {secret}",
                "Content-Type": "application/json",
            }
            if attempt > 0:
                headers["x-stainless-retry-count"] = str(attempt)
            try:
                return await http.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                last_err = exc
                await asyncio.sleep(0.25 * (2**attempt))
        raise RuntimeError(f"interception transport error: {last_err}")

    async def _gate_tool(
        self,
        http: httpx.AsyncClient,
        gate_url: str,
        secret: str,
        tool_call_id: str,
        name: str,
        raw_arguments: str | None,
    ) -> dict[str, Any]:
        try:
            parsed_args: Any = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            parsed_args = raw_arguments
        resp = await http.post(
            gate_url,
            headers={"Authorization": f"Bearer {secret}"},
            json={
                "tool_call_id": tool_call_id,
                "name": name,
                "arguments": parsed_args,
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(data)
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        if isinstance(prompt, str):
            if prompt:
                messages.append({"role": "user", "content": prompt})
        elif prompt:
            messages.extend(message_to_wire(m) for m in prompt)

        http = _shared_http_client()
        chat_url = f"{endpoint.rstrip('/')}/chat/completions"
        model_name = ctx.model or "default"

        async with AsyncExitStack() as mcp_stack:
            if mcp_urls:
                mcp_headers = self.config.resolve_mcp_headers(mcp_urls)
                mcp_cfg = {
                    "mcpServers": {
                        name: {
                            "url": str(url),
                            "headers": mcp_headers.get(name, {}),
                            "timeout": self.config.tool_timeout,
                        }
                        for name, url in mcp_urls.items()
                    }
                }
                tools, dispatch, servers = await asyncio.wait_for(
                    connect_mcp(mcp_cfg, mcp_stack, set()),
                    timeout=60.0,
                )
            else:
                tools, dispatch, servers = [], {}, {}

            while True:
                if trace.stop_condition is not None:
                    return ProgramResult(exit_code=0, stdout="", stderr="")

                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "stream": False,
                }
                if tools:
                    payload["tools"] = tools

                try:
                    resp = await self._post_chat_completion(
                        http, chat_url, secret, payload
                    )
                except Exception as exc:
                    return ProgramResult(
                        exit_code=MODEL_TRANSPORT_ERROR_EXIT_CODE,
                        stdout="",
                        stderr=str(exc),
                    )

                if resp.status_code != 200:
                    text = resp.text
                    if trace.stop_condition is not None or _is_expected_stop_response(
                        resp.status_code, text
                    ):
                        return ProgramResult(exit_code=0, stdout="", stderr="")
                    return ProgramResult(
                        exit_code=1,
                        stdout="",
                        stderr=f"HTTP {resp.status_code} from {chat_url}: {text[:1000]}",
                    )

                completion = ModdedChatCompletion.model_validate(resp.json())
                msg = completion.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))
                if not msg.tool_calls:
                    return ProgramResult(exit_code=0, stdout="", stderr="")

                for call in msg.tool_calls:
                    fn = getattr(call, "function", None)
                    if fn is None:
                        continue
                    name = fn.name
                    raw_args = fn.arguments or "{}"
                    if tool_interception_url:
                        decision = await self._gate_tool(
                            http,
                            tool_interception_url,
                            secret,
                            call.id,
                            name,
                            raw_args,
                        )
                        if decision.get("action") == "stop":
                            return ProgramResult(exit_code=0, stdout="", stderr="")
                        if decision.get("action") == "deny":
                            messages.append(bound_tool_message(decision["message"]))
                            continue
                    try:
                        tool_args = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        content: Any = (
                            f"error: invalid JSON in tool arguments ({exc}); resend valid JSON"
                        )
                    else:
                        if not isinstance(tool_args, dict):
                            content = (
                                f"error: tool arguments must be a JSON object, got {type(tool_args).__name__}"
                            )
                        elif name in dispatch:
                            content = await call_mcp(servers, dispatch, name, tool_args)
                        else:
                            content = f"error: unknown tool {name!r}"

                    messages.append(
                        bound_tool_message(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": content,
                                "name": name,
                            }
                        )
                    )
