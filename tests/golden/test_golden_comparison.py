"""How exactly numbers are compared, on the chip they were recorded with and elsewhere."""
import codec
import pytest


@pytest.fixture(autouse=True)
def nothing_counted_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """What happens here does not belong into the line at the end of the run."""
    monkeypatch.setattr(codec, "passed_near_zero", {})


@pytest.mark.parametrize("got, wanted, is_same", [
    (1000.0005, 1000.0, True), (1000.002, 1000.0, False),  # one part in a million of its size
    (1e-7, 2e-7, False),  # small numbers too
    (6e-15, 0.0, True), (1e-12, 0.0, False)])
def test_elsewhere_a_number_may_differ_by_a_part_of_its_size(
        monkeypatch: pytest.MonkeyPatch, got: float, wanted: float, is_same: bool) -> None:
    monkeypatch.setattr(codec, "IS_RECORDING_MACHINE", False)
    assert (not codec.differences(got, wanted)) == is_same


def test_on_the_recording_chip_the_last_bit_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "IS_RECORDING_MACHINE", True)
    assert codec.differences(0.1 + 0.2, 0.3)
    assert "to the last bit" in codec.how_exact(leave_out=lambda _: False)


def test_a_chip_that_cannot_be_read_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "IS_RECORDING_MACHINE", False)
    monkeypatch.setattr(codec, "CHIP", "")
    monkeypatch.setattr(codec.sys, "platform", "darwin")
    told = codec.how_exact(leave_out=lambda _: False)
    assert "LENIENT" in told and "could not be read" in told
