"""Tests for local and Runtime credential providers."""

import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from app.mcp.auth import (
    LocalCredentialProvider,
    RuntimeCredentialProvider,
    create_credential_provider,
)


class MockMetadataAccessor:
    def __init__(self, credentials=None):
        self.credentials = list(credentials or [])
        self.calls = 0
        self.lock = threading.Lock()

    def get_credential(self):
        with self.lock:
            self.calls += 1
            index = min(self.calls - 1, len(self.credentials) - 1)
            credential = self.credentials[index]

        time.sleep(0.02)
        return credential


def make_credential(expire_at):
    return SimpleNamespace(
        access="TEST_AK",
        secret="TEST_SK",
        security_token="TEST_TOKEN",
        expire_at=expire_at,
    )


class CredentialProviderTests(unittest.TestCase):

    def test_local_provider_reads_environment(self):
        env = {
            "HUAWEICLOUD_SDK_AK": "LOCAL_AK",
            "HUAWEICLOUD_SDK_SK": "LOCAL_SK",
            "HUAWEICLOUD_SDK_SECURITY_TOKEN": "LOCAL_TOKEN",
        }

        with patch.dict(os.environ, env, clear=True):
            provider = LocalCredentialProvider()
            self.assertEqual(
                provider.get_credentials(),
                ("LOCAL_AK", "LOCAL_SK", "LOCAL_TOKEN"),
            )

        print("PASS: local credentials")

    def test_local_provider_requires_ak_sk(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                LocalCredentialProvider().get_credentials()

        print("PASS: local credentials validation")

    def test_runtime_provider_caches_credentials(self):
        accessor = MockMetadataAccessor([
            make_credential(time.time() + 3600),
        ])
        provider = RuntimeCredentialProvider(accessor)

        first = provider.get_credentials()
        second = provider.get_credentials()

        self.assertEqual(first, second)
        self.assertEqual(accessor.calls, 1)

        print("PASS: Runtime credential cache")

    def test_runtime_provider_refreshes_near_expiration(self):
        accessor = MockMetadataAccessor([
            make_credential(time.time() + 100),
            make_credential(time.time() + 3600),
        ])
        provider = RuntimeCredentialProvider(accessor)

        first = provider.get_credentials()
        second = provider.get_credentials()

        self.assertEqual(first, second)
        self.assertEqual(accessor.calls, 2)

        print("PASS: Runtime credential refresh")

    def test_runtime_provider_rejects_expired_credentials(self):
        accessor = MockMetadataAccessor([
            make_credential(time.time() - 10),
        ])
        provider = RuntimeCredentialProvider(accessor)

        with self.assertRaises(RuntimeError):
            provider.get_credentials()

        print("PASS: expired credential rejection")

    def test_runtime_provider_rejects_incomplete_credentials(self):
        incomplete = SimpleNamespace(
            access="TEST_AK",
            secret="TEST_SK",
            security_token=None,
            expire_at=time.time() + 3600,
        )
        accessor = MockMetadataAccessor([incomplete])
        provider = RuntimeCredentialProvider(accessor)

        with self.assertRaises(RuntimeError):
            provider.get_credentials()

        print("PASS: incomplete credential rejection")

    def test_runtime_provider_concurrent_access(self):
        accessor = MockMetadataAccessor([
            make_credential(time.time() + 3600),
        ])
        provider = RuntimeCredentialProvider(accessor)

        with ThreadPoolExecutor(max_workers=10) as executor:
            results = list(
                executor.map(
                    lambda _: provider.get_credentials(),
                    range(20),
                )
            )

        self.assertEqual(accessor.calls, 1)
        self.assertTrue(all(item == results[0] for item in results))

        print("PASS: concurrent credential refresh protection")

    def test_provider_factory_selects_mode(self):
        with patch.dict(
            os.environ,
            {"ZHIYING_CREDENTIAL_MODE": "local"},
            clear=True,
        ):
            self.assertIsInstance(
                create_credential_provider(),
                LocalCredentialProvider,
            )

        with patch.dict(
            os.environ,
            {"ZHIYING_CREDENTIAL_MODE": "invalid"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                create_credential_provider()

        print("PASS: credential provider mode selection")


if __name__ == "__main__":
    unittest.main(verbosity=2)
