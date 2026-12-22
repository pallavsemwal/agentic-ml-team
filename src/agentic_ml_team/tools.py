"""Agent tools: the one registry every tool an agent may call goes through.

Approving a request and scoring the sealed test set belong to the user, so no tool may expose
``mlteam approve`` or ``mlteam final-test``, or the functions behind them. The registry refuses
such a tool when it is registered, and it is the only place that hands tools to Claude.

The check reads the tool before it is ever run: through wrappers, partials and bound methods,
into the functions of this package and of the tool's own module that it calls, and at the names
in their code, and the text in the tool's own. So a tool cannot reach those commands by calling
them, by calling what they call, or by running them as a command. It cannot see code that is
built while the tool runs, or reached through other libraries; tools must not do that.
"""

import functools
import re
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool

from agentic_ml_team import approvals, scoring
from agentic_ml_team.errors import MlteamError


class ForbiddenTool(MlteamError):
    """A tool would let an agent approve something or score the sealed test set."""


# What the user's commands run. Rejecting goes through the same function as approving.
_FORBIDDEN_FUNCTIONS: tuple[Callable[..., Any], ...] = (approvals.decide, scoring.score_test_set)
_FORBIDDEN_NAMES = frozenset({*(f.__name__ for f in _FORBIDDEN_FUNCTIONS), "approve", "final_test"})
# The commands as typed, and as named in a tool's name, description or code.
_FORBIDDEN_TEXT = re.compile(r"(?<![a-z])(approve|final[-_ ]?test)(?![a-z])", re.IGNORECASE)
_PACKAGE = __name__.split(".")[0]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    function: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, function: Callable[..., Any]) -> Tool:
        """Add a tool, unless it exposes approving or the final test, or the name is taken."""
        reason = _forbidden(name, description, function)
        if reason is not None:
            raise ForbiddenTool(f"tool {name!r} is refused: {reason}")
        if name in self._tools:
            raise MlteamError(f"a tool named {name!r} is already registered")
        tool = Tool(name, description, function)
        self._tools[name] = tool
        return tool

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def bind(self, chat: BaseChatModel) -> Runnable[Any, Any]:
        """Give Claude these tools, and only these. The only way an agent gets tools."""
        return chat.bind_tools(
            [
                StructuredTool.from_function(t.function, name=t.name, description=t.description)
                for t in self
            ]
        )


# Every agent's tools. None yet: later tickets register them here.
REGISTRY = ToolRegistry()


def _forbidden(name: str, description: str, function: Callable[..., Any]) -> str | None:
    for label, words in (("name", name), ("description", description)):
        if _FORBIDDEN_TEXT.search(words):
            return f"its {label} mentions approving or the final test"
    for part, own in _parts(function, set(), own=True):
        if isinstance(part, str):
            match = _FORBIDDEN_TEXT.search(part)
            if match:
                return f"it runs {match.group(0)!r}"
            continue
        if any(part is f for f in _FORBIDDEN_FUNCTIONS) or (
            getattr(part, "__name__", None) in _FORBIDDEN_NAMES
        ):
            return f"it reaches {part.__qualname__}, which only the user may run"
        if isinstance(part, types.FunctionType):
            found = _search_code(part.__code__, text=own)
            if found is not None:
                return f"{part.__qualname__} refers to {found!r}"
    return None


def _parts(function: Any, seen: set[int], own: bool) -> Iterator[tuple[Any, bool]]:
    """The tool and all it can reach: what it wraps, the arguments bound into it, and the
    functions of this package that its code calls. Text bound into it comes out as ``str``.

    ``own`` is false for functions the tool calls: their text is not checked, as it may well
    tell the user how to approve.
    """
    if isinstance(function, str):
        yield function, own
        return
    if isinstance(function, (list, tuple, set, frozenset)):
        for item in function:
            yield from _parts(item, seen, own)
        return
    if isinstance(function, dict):
        for item in function.values():
            yield from _parts(item, seen, own)
        return
    if not callable(function) or id(function) in seen:
        return
    seen.add(id(function))
    yield function, own
    if isinstance(function, functools.partial):
        yield from _parts(function.func, seen, own)
        yield from _parts([*function.args, *function.keywords.values()], seen, own)
    if isinstance(function, types.MethodType):
        yield from _parts(function.__func__, seen, own)
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is not None:
        yield from _parts(wrapped, seen, own)
    if isinstance(function, types.FunctionType):
        yield from _parts(list(_called(function)), seen, own=False)
    elif not isinstance(function, (type, types.BuiltinFunctionType)):
        yield from _parts(type(function).__call__, seen, own)


def _called(function: types.FunctionType) -> Iterator[Any]:
    """Functions of this package, or of the caller's module, that the code names, directly or
    as ``module.name``.
    """
    scope = function.__globals__
    names = _names(function.__code__)
    modules = [v for v in scope.values() if isinstance(v, types.ModuleType)]
    for name in names:
        for found in (scope.get(name), *(getattr(m, name, None) for m in modules)):
            if isinstance(found, types.FunctionType) and (
                found.__module__.startswith(_PACKAGE) or found.__module__ == function.__module__
            ):
                yield found


def _names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _names(constant)
    return names


def _search_code(code: types.CodeType, text: bool) -> str | None:
    for name in code.co_names:
        if name in _FORBIDDEN_NAMES:
            return name
    for constant in code.co_consts:
        if isinstance(constant, str) and text:
            match = _FORBIDDEN_TEXT.search(constant)
            if match:
                return match.group(0)
        elif isinstance(constant, types.CodeType):
            found = _search_code(constant, text)
            if found is not None:
                return found
    return None
