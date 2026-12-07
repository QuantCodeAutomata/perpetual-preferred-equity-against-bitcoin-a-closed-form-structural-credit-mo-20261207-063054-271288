"""Pytest configuration. The replication uses no market data, so no market_data tests exist."""


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: tests that need live market data (none in this repository)")
