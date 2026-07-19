"""Research ranking — keep/discard metric for continuous loop."""

from __future__ import annotations

import os


def rank_mode() -> str:
    """sharpe | return | score"""
    return os.getenv("RESEARCH_RANK", "sharpe").strip().lower()


def research_score(
    total_return: float,
    turnover: float,
    max_drawdown: float,
) -> float:
    """
    Composite keep score (maximize).

    score = return - λ·max(0, turnover - target) - μ·|max_dd|
    """
    target = float(os.getenv("RESEARCH_TURNOVER_TARGET", "50"))
    lam = float(os.getenv("RESEARCH_TURNOVER_PENALTY", "0"))
    mu = float(os.getenv("RESEARCH_DD_PENALTY", "0"))
    over = max(0.0, turnover - target)
    return total_return - lam * over - mu * abs(max_drawdown)


def rank_value(
    *,
    sharpe: float,
    total_return: float,
    turnover: float,
    max_drawdown: float,
) -> float:
    mode = rank_mode()
    if mode == "return":
        return total_return
    if mode == "score":
        return research_score(total_return, turnover, max_drawdown)
    return sharpe


def rank_label() -> str:
    return rank_mode()
