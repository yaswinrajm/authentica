import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient
from backend.main import app, API_KEY
from backend.database import Base, engine, get_db
from sqlalchemy.orm import sessionmaker
from io import BytesIO

# Test DB Setup
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

def test_upload_no_auth():
    response = client.post("/upload")
    assert response.status_code == 403 # Missing auth header (FastAPI handles this as 403 Forbidden for missing APIKeyHeader)

def test_upload_invalid_auth():
    response = client.post("/upload", headers={"X-API-Key": "wrong_key"})
    assert response.status_code == 401

def test_upload_valid_auth_invalid_file_type():
    file_content = b"fake video content"
    response = client.post(
        "/upload",
        headers={"X-API-Key": API_KEY},
        files={"file": ("test.txt", BytesIO(file_content), "text/plain")}
    )
    assert response.status_code == 400
    assert "Invalid file type" in response.json()["detail"]

def test_analyze_file_not_found():
    response = client.post(
        "/analyze",
        headers={"X-API-Key": API_KEY},
        json={"file_path": "nonexistent_file.mp4"}
    )
    assert response.status_code == 404

def test_status_not_found():
    response = client.get(
        "/status/fake_uuid_123",
        headers={"X-API-Key": API_KEY}
    )
    assert response.status_code == 404
