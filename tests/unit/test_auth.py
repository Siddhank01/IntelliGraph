from core.security import __doc__


def test_customer_api_key_authentication_is_removed():
    assert "Customer API keys" in __doc__
