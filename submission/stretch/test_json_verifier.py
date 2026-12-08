"""Tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import verify_json_net_quantity


@pytest.mark.stretch
def test_json_verifier_valid():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12") == 1.0
    assert verify_json_net_quantity('  {"net_quantity": -24}  ', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


@pytest.mark.stretch
def test_json_verifier_blocks_duplicate_keys():
    assert verify_json_net_quantity('{"net_quantity": 99, "net_quantity": 12}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


@pytest.mark.stretch
def test_json_verifier_blocks_bool_and_wrong_types():
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "12"}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12.0}', "12") == 0.0


@pytest.mark.stretch
def test_json_verifier_blocks_wrong_value_and_truncated():
    assert verify_json_net_quantity('{"net_quantity": 13}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json_net_quantity('{"other": 12}', "12") == 0.0
    assert verify_json_net_quantity("not json", "12") == 0.0
