"""Robot agents that are not part of ManiSkill (registered on demand)."""


def register_all() -> list[str]:
    from .doosan import register_agents

    return register_agents()
