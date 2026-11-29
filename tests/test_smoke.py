import importlib.metadata





def test_version_package() -> None:
    assert importlib.metadata.version("steel-defects") == "0.1.0"

x = 1