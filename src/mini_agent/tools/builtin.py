"""Small deterministic tools suitable for local demonstrations."""

import ast
import json
import operator
from pathlib import Path
from typing import Any, Callable

from ..session import atomic_write_json
from ..types import ToolContext, ToolSpec
from .registry import ToolRegistry

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.UAdd: operator.pos, ast.USub: operator.neg,
}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}
_CITIES = {
    "北京": (3, 12, "晴转多云", "3级北风"),
    "上海": (8, 15, "多云", "2级东风"),
    "深圳": (18, 25, "晴", "2级南风"),
    "杭州": (7, 14, "小雨", "3级东北风"),
    "成都": (6, 13, "阴", "2级微风"),
}


def _calculator(expression: str) -> Any:
    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(visit(node.right)) > 100:
                raise ValueError("Exponent is too large")
            return _OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            return _FUNCS[node.func.id](*(visit(arg) for arg in node.args))
        raise ValueError("Unsupported expression or syntax")
    try:
        return visit(ast.parse(expression, mode="eval"))
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero") from exc


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    async def todo(args: dict[str, Any], ctx: ToolContext) -> str:
        root = (ctx.data_dir / "todos").resolve()
        path = (root / f"{ctx.session_id}.json").resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid session ID for todo storage")
        data = {"next_id": 1, "items": []}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        action = args["action"]
        if action == "add":
            item = {"id": f"T{data['next_id']}", "title": args["title"], "done": False}
            data["next_id"] += 1
            data["items"].append(item)
            receipt = f"Added {item['id']}: {item['title']}"
            atomic_write_json(path, data)
        elif action in ("done", "delete"):
            item = next((x for x in data["items"] if x["id"] == args["id"]), None)
            if item is None:
                return f"Todo {args['id']} not found. Pending: " + _pending(data)
            if action == "done":
                item["done"] = True
                receipt = f"Completed {item['id']}: {item['title']}"
            else:
                data["items"].remove(item)
                receipt = f"Deleted {item['id']}: {item['title']}"
            atomic_write_json(path, data)
        else:
            return "Pending: " + _pending(data)
        return receipt + ". Pending: " + _pending(data)

    async def calculator(args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            return str(_calculator(args["expression"]))
        except (ValueError, TypeError, OverflowError) as exc:
            return f"Calculation error: {exc}"

    async def weather(args: dict[str, Any], ctx: ToolContext) -> str:
        city, day = args["city"], args.get("date", "today")
        if city not in _CITIES:
            return f"No mock weather for {city}. Available: {', '.join(_CITIES)}"
        low, high, condition, wind = _CITIES[city]
        if day == "tomorrow":
            low += 1
            high += 1
        clothing = "建议穿卫衣或外套" if low < 12 else "轻便衣物即可"
        umbrella = "建议带伞" if "雨" in condition else "通常无需带伞"
        return f"{city}{'明天' if day == 'tomorrow' else '今天'}：{low}–{high}°C，{condition}，{wind}。{clothing}，{umbrella}。"

    async def search(args: dict[str, Any], ctx: ToolContext) -> str:
        query = args["query"].casefold()
        docs = _documents(ctx.docs_dir)
        preset = {
            "周报": "weekly_report_template.md 周报模板包含本周完成、数据结果、问题风险和下周计划。",
            "北京": "beijing_travel_guide.md 北京出行可安排故宫、天坛与地铁路线。",
            "项目": "project_notes.md 项目记录关注里程碑、负责人和待解决事项。",
        }
        docs.update(preset)
        hits = []
        for name, text in docs.items():
            if query in (name + " " + text).casefold() or any(
                token and token.casefold() in text.casefold()
                for token in query.split()
            ):
                hits.append(f"[{name}] {text[:500]}")
        return "\n".join(hits) if hits else "No matching local documents."

    async def read_docs(args: dict[str, Any], ctx: ToolContext) -> str:
        root = ctx.docs_dir.resolve()
        target = (root / args["filename"]).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Document path must stay inside docs_dir")
        if not target.is_file():
            raise FileNotFoundError(args["filename"])
        return target.read_text(encoding="utf-8")

    registry.register(ToolSpec("todo", "Add, list, complete, or delete this session's todos.",
        _schema({"action": {"type": "string", "enum": ["add", "list", "done", "delete"]},
                 "title": {"type": "string"}, "id": {"type": "string"}}, ["action"]),
        False, False, todo))
    registry.register(ToolSpec("calculator", "Safely evaluate a math expression.",
        _schema({"expression": {"type": "string"}}, ["expression"]), True, True, calculator))
    registry.register(ToolSpec("weather", "Get deterministic mock weather.",
        _schema({"city": {"type": "string"}, "date": {"type": "string",
                 "enum": ["today", "tomorrow"]}}, ["city"]), True, True, weather))
    registry.register(ToolSpec("search", "Search local example knowledge and documents.",
        _schema({"query": {"type": "string"}}, ["query"]), True, True, search))
    registry.register(ToolSpec("read_docs", "Read a UTF-8 file under docs_dir.",
        _schema({"filename": {"type": "string"}}, ["filename"]), True, True, read_docs))
    return registry


def _pending(data: dict[str, Any]) -> str:
    items = [f"{x['id']} {x['title']}" for x in data["items"] if not x["done"]]
    return "; ".join(items) if items else "none"


def _documents(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {p.name: p.read_text(encoding="utf-8") for p in directory.glob("*.md") if p.is_file()}
