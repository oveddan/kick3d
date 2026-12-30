"""Every scenario, run on the code of today and compared with the original's answer."""
import ball_scenarios  # noqa: F401  (importing a module enters its scenarios in the register)
import body_scenarios  # noqa: F401
import chain_scenarios  # noqa: F401
import codec
import contact_scenarios  # noqa: F401
import fixture_files
import laptop_block_scenarios  # noqa: F401
import missing_number_scenarios  # noqa: F401
import motion_block_scenarios  # noqa: F401
import passer_scenarios  # noqa: F401
import pytest
import refusal_scenarios  # noqa: F401
import sequence_scenarios  # noqa: F401
from scenarios import ADVISORY, SCENARIOS

ALL = [pytest.param(name, marks=pytest.mark.advisory if name in ADVISORY else ())
       for name in SCENARIOS]


@pytest.mark.parametrize("name", ALL)
def test_scenario_answers_as_recorded(name: str) -> None:
    """Same keys, texts, types and numbers to the last bit."""
    label = " (error-path, advisory)" if name in ADVISORY else ""
    codec.assert_same(SCENARIOS[name](), fixture_files.read("answers", name), name + label)
