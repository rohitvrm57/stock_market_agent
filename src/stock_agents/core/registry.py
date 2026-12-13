"""Registry so the CLI (and a future orchestrator) can find agents by name."""

from __future__ import annotations

from typing import Callable

from stock_agents.core.agent import Agent

_REGISTRY: dict[str, Callable[..., Agent]] = {}


def register(name: str):
    def deco(factory: Callable[..., Agent]):
        _REGISTRY[name] = factory
        return factory

    return deco


def get_agent(name: str, **kwargs) -> Agent:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown agent '{name}'. Known: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](**kwargs)


def agent_names() -> list[str]:
    return sorted(_REGISTRY)
