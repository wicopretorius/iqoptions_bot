import pytest


@pytest.fixture
def sample_data():
    return {"price": [1.0, 2.0, 3.0], "label": [0, 1, 0]}
