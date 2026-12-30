"""The register of golden scenarios.

A scenario is a function that runs the code under test on inputs from the fixtures and returns
everything worth comparing. record.py stores its answer from the original code;
test_golden_scenarios.py runs it again on the code of today and compares."""
import functools
from collections.abc import Callable
from typing import Any

# A scenario may return anything the codec can write.
Answer = Any

SCENARIOS: dict[str, Callable[[], Answer]] = {}
# Scenarios of error paths: a difference there is a judgment call, not a broken refactor.
ADVISORY: set[str] = set()


def scenario(group: str, *cases: str, advisory: bool = False) -> Callable[[Callable], Callable]:
    """Registers a function as "group.function-case" once a case, the case being its only
    argument; without cases as "group.function", without arguments."""
    def register(function: Callable) -> Callable:
        """Enters the function in the register and leaves it as it is."""
        plain_name = "%s.%s" % (group, function.__name__)
        entries = {"%s-%s" % (plain_name, case): functools.partial(function, case)
                   for case in cases} or {plain_name: function}
        SCENARIOS.update(entries)
        if advisory:
            ADVISORY.update(entries)
        return function
    return register


def without(answer: dict[str, Any], *keys: str) -> dict[str, Any]:
    """The dictionary without entries that change from run to run (seconds)."""
    return {key: value for key, value in answer.items() if key not in keys}
