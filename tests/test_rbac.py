def test_admin_routes_are_forbidden_for_regular_users(client):
    response = client.post(
        "/api/auth/login",
        json={"email": "member@example.com", "password": "Member-password-123"},
    )
    assert response.status_code == 200
    assert client.get("/api/users").status_code == 403
    assert client.get("/api/history").status_code == 403


def test_admin_can_list_users_and_rotate_refresh_cookie(client):
    response = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "Admin-password-123"},
    )
    assert response.status_code == 200
    assert len(client.get("/api/users").json()) == 2
    refresh_before = client.cookies.get("refresh_token")
    renewed = client.post("/api/auth/refresh")
    assert renewed.status_code == 200
    assert client.cookies.get("refresh_token") != refresh_before
