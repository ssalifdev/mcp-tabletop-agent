from __future__ import annotations

import pytest

from tabletop.agent.router import route


@pytest.mark.parametrize(
    ("text", "skill"),
    [
        ("go home", "go_home"),
        ("Go home!", "go_home"),
        ("return to the home position, please", "go_home"),
        ("home", "go_home"),
        ("STOP!", "go_home"),
        ("halt", "go_home"),
        ("open the gripper", "open_gripper"),
        ("Close gripper.", "close_gripper"),
    ],
)
def test_fast_paths(text: str, skill: str) -> None:
    assert route(text) == skill


@pytest.mark.parametrize(
    "text",
    [
        "put the red cube in the bowl",
        "go home after stacking the cubes",
        "open the gripper and drop the cube",
        "don't stop",
        "move the cube home",
        "",
    ],
)
def test_everything_else_goes_to_the_agent(text: str) -> None:
    assert route(text) is None
