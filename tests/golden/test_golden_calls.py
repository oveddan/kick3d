"""Single calls of the functions of pipeline/live/body3d.py, pipeline/live/sequence.py and pipeline/live/ball.py, as the chain
made them on stored kicks: same answer, and the arguments left in the same state."""
import json

import codec
import fixture_files
import live_today
import names
import pytest

FILE_OF_MODULE = {"body3d": names.BODY3D, "sequence": names.SEQUENCE, "ball": names.BALL}


@pytest.mark.parametrize("pinned", fixture_files.names_in("calls"))
def test_function_answers_as_recorded(pinned: str) -> None:
    """Every recorded call of one function."""
    module, original_name = pinned.split(".")
    function = live_today.look_up(FILE_OF_MODULE[module], original_name)
    for number, call in enumerate(fixture_files.read("calls", pinned)):
        arguments = codec.decode(call["arguments"])
        untouched = codec.encode(arguments, brief=True)
        what = "%s, recorded call %d" % (pinned, number)
        codec.assert_same(function(*arguments), call["answer"], what)
        afterwards = call["afterwards"] or json.loads(json.dumps(untouched))
        codec.assert_same(arguments, afterwards, what + ", its arguments afterwards")
