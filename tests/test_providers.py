def test_providers_include_local_and_default(client):
    response = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "Admin-password-123"},
    )
    assert response.status_code == 200

    payload = client.get("/api/providers").json()
    ids = [provider["id"] for provider in payload["providers"]]
    assert "local" in ids

    local = next(
        provider for provider in payload["providers"] if provider["id"] == "local"
    )
    assert local["configured"] is True
    assert local["models"] == ["semantic-retrieval"]

    # The default provider prefers a configured LLM, but falls back to local.
    llm_configured = any(
        provider["configured"] and provider["id"] != "local"
        for provider in payload["providers"]
    )
    if llm_configured:
        assert payload["default_provider"] != "local"
    else:
        assert payload["default_provider"] == "local"
