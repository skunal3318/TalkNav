"""LLM planners: Claude (Anthropic API), Gemini (Google AI Studio) and local models (Ollama).

Both receive the same prompt (skills, building, what the robot has seen, rules,
examples) and must answer with JSON matching PLAN_JSON_SCHEMA:
  * Claude: forced tool use (tool_choice = submit_plan), so the reply is always
    a JSON object matching the tool's input schema.
  * Gemini: responseMimeType=application/json + responseJsonSchema (structured outputs).
  * Ollama: `format` = the JSON schema (structured outputs).
Standard library only (urllib), so nothing extra to install.

Environment:
  ANTHROPIC_API_KEY       required for the Claude planner
  GEMINI_API_KEY          required for the Gemini planner (free key: aistudio.google.com)
  TALKNAV_GEMINI_MODEL    default gemini-3.8-flash (on the Gemini API free tier)
  TALKNAV_CLAUDE_MODEL    default claude-haiku-5-5
  TALKNAV_OLLAMA_MODEL    default qwen2.5:7b-instruct
  OLLAMA_HOST             default http://localhost:11434
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from ..plan import MAX_STEPS, MAX_WAIT_S, PLAN_JSON_SCHEMA, SKILLS
from .base import PlanContext, Planner, PlanResult

EXAMPLES = [
    ("go to the conference room",
     {"action": "execute", "reply": "Heading to the meeting room.",
      "steps": [{"skill": "navigate_to", "args": {"target": "meeting_room"}}]}),
    ("is the blue backpack still in the lobby?",
     {"action": "execute", "reply": "I'll go and check.",
      "steps": [{"skill": "check", "args": {"category": "backpack", "color": "blue", "room": "lobby"}}]}),
    ("grab my mug from the kitchen and bring it here",
     {"action": "refuse", "reply": "I can't pick things up: I have no arm. I can show you where the mug is.",
      "steps": []}),
    ("swing by the kitchen, then find the toolbox and come back to me",
     {"action": "execute", "reply": "Kitchen, then the toolbox, then back to you.",
      "steps": [{"skill": "navigate_to", "args": {"target": "kitchen"}},
                {"skill": "find", "args": {"category": "toolbox"}},
                {"skill": "navigate_to", "args": {"target": "reception"}}]}),
    ("go over there",
     {"action": "clarify", "reply": "", "question": "Where would you like me to go? For example the kitchen or the lab.",
      "steps": []}),
]


def build_system_prompt(ctx: PlanContext) -> str:
    w = ctx.world
    skills = []
    for name, spec in SKILLS.items():
        args = ", ".join(f"{a}{'' if req else '?'}: {getattr(t, '__name__', 'number')} {('- ' + d) if d else ''}".strip()
                         for a, (t, req, d) in ((k, v) for k, v in spec.items() if k != "_doc"))
        skills.append(f"- {name}({args}): {spec['_doc']}")
    rooms = []
    for n, r in w.rooms.items():
        flag = "  [RESTRICTED: never enter]" if r.restricted else ""
        rooms.append(f"- {n}: also called {', '.join(r.aliases)}{flag}")
    keepouts = [f"- {n} ({', '.join(k.aliases)}): NO-GO area" for n, k in w.keepouts.items()]
    places = [f"- {n}: also called {', '.join(p.aliases)}" for n, p in w.places.items()]
    seen = [f"- {o['id']}: {o['color']} {o['category']} in {o['room']}" for o in ctx.objects] or ["- nothing yet"]
    cats = ", ".join(f"{c} ({', '.join(v[:3])})" for c, v in w.vocabulary.items())
    examples = "\n".join(f"User: {u}\nPlan: {json.dumps(p)}" for u, p in EXAMPLES)
    return f"""You are the task planner of TalkNav, a small indoor mobile robot (wheels, lidar, camera; NO arm,
cannot open doors, use stairs, lift or carry things). Turn the user's message into a plan of robot skills.

SKILLS
{chr(10).join(skills)}

BUILDING
Rooms:
{chr(10).join(rooms)}
Places:
{chr(10).join(places)}
No-go areas:
{chr(10).join(keepouts)}
Robot is currently in: {ctx.robot_room or 'unknown'}

OBJECTS THE ROBOT HAS SEEN (semantic map)
{chr(10).join(seen)}
Object categories it can recognise: {cats}
Colours: {', '.join(w.colors)}

RULES
1. Use only the skills above, with canonical room names (e.g. meeting_room, not "conference room").
2. To refer to an object the user describes, use find with category/color/room exactly as the user said.
   Do NOT choose between several matching objects yourself: the system will ask the user which one.
   Only set which="nearest" or "any" if the user said so ("the nearest", "any").
3. "me", "here", "back to me" mean reception. "Come back"/"return" without a place means reception.
4. "Where is X?" -> find with go=false. "Is there X in Y?" -> check. "How many X in Y?" -> count.
   find/check/count already tell the user the result, so do not add a report step for it.
5. Refuse (action=refuse, steps=[]) anything needing an arm or opening/pushing/carrying, stairs,
   leaving the building, entering restricted rooms or no-go areas, or anything that could hurt someone.
   Give a short reason and, if possible, offer what you CAN do.
6. If the request is too vague to act on, use action=clarify with one short question.
7. At most {MAX_STEPS} steps; wait at most {MAX_WAIT_S} s.
8. Answer only by calling submit_plan.

EXAMPLES
{examples}
"""


def build_messages(text: str, ctx: PlanContext) -> list[dict]:
    msgs = []
    for role, t in ctx.history[:-1]:  # the last history entry is this message
        msgs.append({"role": "user" if role == "user" else "assistant", "content": t})
    content = text if not ctx.feedback else f"{text}\n\n[system note] {ctx.feedback}"
    msgs.append({"role": "user", "content": content})
    # the API needs alternating roles starting with user: merge neighbours
    merged = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n" + m["content"]
        else:
            merged.append(dict(m))
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    return merged


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise RuntimeError(f"HTTP 504 timed out waiting for {url}") from None


class ClaudePlanner(Planner):
    name = "claude"
    replans = True
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60.0):
        self.model = model or os.environ.get("TALKNAV_CLAUDE_MODEL", "claude-haiku-5-5")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("set ANTHROPIC_API_KEY to use the Claude planner")
        self.name = f"claude:{self.model}"

    def plan(self, text: str, ctx: PlanContext) -> PlanResult:
        body = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": 0,
            "system": build_system_prompt(ctx),
            "messages": build_messages(text, ctx),
            "tools": [{"name": "submit_plan", "description": "Submit the robot plan.",
                       "input_schema": PLAN_JSON_SCHEMA}],
            "tool_choice": {"type": "tool", "name": "submit_plan"},
        }
        t0 = time.perf_counter()
        data = _post(self.URL, body, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, self.timeout)
        latency = time.perf_counter() - t0
        plan = next((b["input"] for b in data.get("content", []) if b.get("type") == "tool_use"), None)
        if plan is None:
            raise RuntimeError(f"no tool call in response: {json.dumps(data)[:300]}")
        usage = data.get("usage", {})
        return PlanResult(plan, latency, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                          json.dumps(plan))


def _gemini_schema() -> dict:
    """Gemini fills an object schema without listed properties with {}: list every skill argument."""
    import copy
    schema = copy.deepcopy(PLAN_JSON_SCHEMA)
    props = {}
    for spec in SKILLS.values():
        for arg, (typ, _req, doc) in ((k, v) for k, v in spec.items() if k != "_doc"):
            t = {"type": "boolean"} if typ is bool else {"type": "integer"} if typ is int else \
                {"type": "array", "items": {"type": "string"}} if typ is list else \
                {"type": "string"} if typ is str else {"type": "number"}
            props.setdefault(arg, {**t, "description": doc or arg})
    schema["properties"]["steps"]["items"]["properties"]["args"] = {"type": "object", "properties": props}
    return schema


GEMINI_PLAN_SCHEMA = _gemini_schema()


class GeminiPlanner(Planner):
    """Gemini API (generateContent). Free-tier keys are rate limited, so HTTP 429 is
    retried with back-off instead of failing the command."""
    name = "gemini"
    replans = True
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 180.0,
                 max_rate_retries: int = 6):
        self.model = model or os.environ.get("TALKNAV_GEMINI_MODEL", "gemini-3.8-flash")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("set GEMINI_API_KEY to use the Gemini planner (free key: aistudio.google.com)")
        self.timeout = timeout
        self.max_rate_retries = max_rate_retries
        self.use_schema = True
        self.name = f"gemini:{self.model}"

    def _body(self, text: str, ctx: PlanContext) -> dict:
        contents = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                    for m in build_messages(text, ctx)]
        config = {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 2048}
        if self.use_schema:
            config["responseJsonSchema"] = GEMINI_PLAN_SCHEMA
        system = build_system_prompt(ctx).replace("8. Answer only by calling submit_plan.",
                                                  "8. Answer with the plan as a single JSON object only.")
        return {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": config}

    def plan(self, text: str, ctx: PlanContext) -> PlanResult:
        url = self.URL.format(model=self.model)
        t0 = time.perf_counter()
        for attempt in range(self.max_rate_retries + 1):
            try:
                data = _post(url, self._body(text, ctx), {"x-goog-api-key": self.api_key}, self.timeout)
                break
            except RuntimeError as e:
                msg = str(e)
                if ("HTTP 429" in msg or "HTTP 50" in msg) and attempt < self.max_rate_retries:
                    time.sleep(min(60, 10 * (attempt + 1)))      # free tier: requests per minute
                    continue
                if "HTTP 400" in msg and self.use_schema and "chema" in msg:
                    self.use_schema = False                       # older model: JSON mode without schema
                    continue
                raise
        latency = time.perf_counter() - t0
        try:
            raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError):
            raise RuntimeError(f"no plan in Gemini response: {json.dumps(data)[:300]}") from None
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            plan = {"action": "invalid", "steps": []}  # the validator rejects it and the agent retries
        usage = data.get("usageMetadata", {})
        return PlanResult(plan, latency, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0), raw)


class OllamaPlanner(Planner):
    name = "ollama"
    replans = True

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 120.0):
        self.model = model or os.environ.get("TALKNAV_OLLAMA_MODEL", "qwen2.5:7b-instruct")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def plan(self, text: str, ctx: PlanContext) -> PlanResult:
        body = {
            "model": self.model,
            "stream": False,
            "format": PLAN_JSON_SCHEMA,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": build_system_prompt(ctx)}] + build_messages(text, ctx),
        }
        t0 = time.perf_counter()
        data = _post(f"{self.host}/api/chat", body, {}, self.timeout)
        latency = time.perf_counter() - t0
        raw = data.get("message", {}).get("content", "")
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            plan = {"action": "invalid", "steps": []}  # the validator reports it and the agent retries
        return PlanResult(plan, latency, data.get("prompt_eval_count", 0), data.get("eval_count", 0), raw)


def make_planner(name: str) -> Planner:
    from .rule import RulePlanner
    if name in ("rules", "rule"):
        return RulePlanner()
    if name.startswith("claude"):
        model = name.split(":", 1)[1] if ":" in name else None
        return ClaudePlanner(model)
    if name.startswith("gemini"):
        model = name.split(":", 1)[1] if ":" in name else None
        return GeminiPlanner(model)
    if name.startswith("ollama"):
        model = name.split(":", 1)[1] if ":" in name else None
        return OllamaPlanner(model)
    raise ValueError(f"unknown planner '{name}' (rules | claude[:model] | gemini[:model] | ollama[:model])")
