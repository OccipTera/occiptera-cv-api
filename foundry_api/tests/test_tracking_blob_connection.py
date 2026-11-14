"""Blob credentials are explicit in local development and managed in Azure."""

import pytest

from foundry_api.config import load_settings


def test_explicit_connection_string_is_used(monkeypatch):
    connection_string = (
        "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
        "AccountKey=emulator-key;BlobEndpoint=http://azurite:10000/devstoreaccount1;"
    )
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", connection_string)
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", "http://azurite:10000/devstoreaccount1")
    assert load_settings().blob.connection_string == connection_string


def test_local_blob_requires_environment_connection_string(monkeypatch):
    monkeypatch.delenv("AZURE_BLOB_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", "http://azurite:10000/devstoreaccount1")
    monkeypatch.setenv("AZURE_BLOB_AUTH_MODE", "connection_string")
    with pytest.raises(ValueError, match="Set AZURE_BLOB_CONNECTION_STRING"):
        load_settings()


def test_blank_connection_string_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "   ")
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", "http://azurite:10000/devstoreaccount1")
    monkeypatch.setenv("AZURE_BLOB_AUTH_MODE", "connection_string")
    with pytest.raises(ValueError, match="Set AZURE_BLOB_CONNECTION_STRING"):
        load_settings()


def test_blob_worker_can_load_settings_without_table_credentials(monkeypatch):
    from foundry_api.blob.client import BlobClient

    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("AZURE_TABLE_AUTH_MODE", "disabled")
    settings = load_settings()

    assert settings.storage.auth_mode == "disabled"
    assert isinstance(BlobClient(settings.blob), BlobClient)


def test_disabled_table_storage_cannot_be_used(monkeypatch):
    from foundry_api.storage.table_client import TableClientFactory

    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("AZURE_TABLE_AUTH_MODE", "disabled")

    with pytest.raises(ValueError, match="Table Storage is disabled"):
        TableClientFactory(load_settings().storage)
