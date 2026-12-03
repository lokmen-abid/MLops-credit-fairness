import pytest

pytest.importorskip("mlflow.sklearn")
from src.train import VARIANTS, train  # noqa: E402


def test_variante_inconnue_refusee():
    with pytest.raises(ValueError, match="variante inconnue"):
        train(variant="nimporte-quoi")


def test_variantes_attendues():
    assert VARIANTS == ("standard", "biased", "mitigated")