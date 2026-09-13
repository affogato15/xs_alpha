"""Smoke test — verifies the package imports and pytest is wired up."""


def test_package_imports():
    import src  # noqa: F401


def test_settings_paths_resolve():
    from src.settings import BASE_DIR, CONFIGS_DIR

    assert BASE_DIR.exists()
    assert CONFIGS_DIR.parent == BASE_DIR
