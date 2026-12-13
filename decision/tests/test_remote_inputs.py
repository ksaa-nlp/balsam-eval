"""The runner's inputs: the platform's pool files, request config and env."""

from __future__ import annotations

import base64
import io
import json

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from decisioneval.remote.config import ConfigError, load_config
from decisioneval.remote.normalize import DEFAULT_INSTRUCTION, NotMcqPool, normalize_pool
from decisioneval.remote.runner import open_store
from decisioneval.remote.storage import GcsStore, LocalStore, S3Store, StorageError

ITEM = {
    "id": "q-1",
    "instruction": "اختر",
    "input": "نص",
    "mcq": ["نعم", "لا"],
    "output": "نعم",
    "dataset_item_id": 991,
}


# -- pool files ----------------------------------------------------------


def test_a_platform_pool_with_a_title_case_header_and_flat_rows_is_normalised():
    raw = {
        "Type Of Result": "MCQ",
        "category": 7,
        "task": 11,
        "data": [ITEM, {**ITEM, "id": "q-dev", "split_type": "dev"}],
    }

    pool = normalize_pool(raw, "dev/ns/pools/cat-7/a.json")

    assert pool.document["name"] == "dev/ns/pools/cat-7/a.json"
    assert pool.category == "7" and pool.task == "11"
    test_items = pool.document["data"]["test"]
    assert [item["id"] for item in test_items] == ["q-1"]  # the dev row is not scored
    assert test_items[0]["input"] == ["نص"]  # a bare string input becomes a list
    assert "dataset_item_id" not in test_items[0]
    assert pool.dataset_item_id("q-1") == 991


def test_a_legacy_pool_nested_under_json_takes_category_and_task_from_outside():
    raw = {
        "category": 3,
        "task": 4,
        "json": {"type_of_result": "mcq", "data": {"test": [ITEM], "dev": []}},
    }

    pool = normalize_pool(raw, "p.json")

    assert (pool.category, pool.task) == ("3", "4")
    assert len(pool.document["data"]["test"]) == 1


@pytest.mark.parametrize("instruction", [None, "", "   "])
def test_an_item_without_an_instruction_gets_the_default_one(instruction):
    item = {key: value for key, value in ITEM.items() if key != "instruction"}
    if instruction is not None:
        item["instruction"] = instruction

    pool = normalize_pool({"type_of_result": "mcq", "data": [item]}, "p.json")

    assert pool.document["data"]["test"][0]["instruction"] == DEFAULT_INSTRUCTION


@pytest.mark.parametrize(
    "raw, reason",
    [
        ({"Type of result": "Generative", "data": {"test": [ITEM]}}, "not MCQ"),
        ({"data": {"test": [ITEM]}}, "missing"),
        ({"Type of result": "MCQ", "data": {"dev": [ITEM]}}, "test split"),
        ([ITEM], "not a JSON object"),
    ],
)
def test_pools_a_decision_model_cannot_answer_are_rejected_with_a_reason(raw, reason):
    with pytest.raises(NotMcqPool, match=reason):
        normalize_pool(raw, "p.json")


# -- environment ---------------------------------------------------------


def test_the_request_config_is_read_from_base64():
    encoded = base64.b64encode(json.dumps({"url": "https://m"}).encode()).decode()
    config = load_config({"REQUEST_CONFIG_B64": encoded, "JOB_ID": "42"})
    assert config.request_config == {"url": "https://m"}
    assert config.job_id == "42"
    assert not config.uses_bucket and not config.reports_outcome


def test_a_bucket_without_its_paths_is_a_configuration_error():
    with pytest.raises(ConfigError, match="POOL_FILES, RESULTS_PATH, JOB_ID, API_HOST, FINALIZE_TOKEN"):
        load_config({"REQUEST_CONFIG": "{}", "GCLOUD_BUCKET": "b"})


def test_a_bucket_job_without_finalize_credentials_is_a_configuration_error():
    environ = {"REQUEST_CONFIG": "{}", "GCLOUD_BUCKET": "b", "POOL_FILES": "p.json", "RESULTS_PATH": "r", "JOB_ID": "7"}
    with pytest.raises(ConfigError, match="API_HOST, FINALIZE_TOKEN"):
        load_config(environ)
    assert load_config({**environ, "API_HOST": "https://api", "FINALIZE_TOKEN": "t"}).reports_outcome


@pytest.mark.parametrize(
    "environ",
    [
        {},
        {"REQUEST_CONFIG_B64": "%%%"},
        {"REQUEST_CONFIG": "[1]"},
        {"REQUEST_CONFIG": "{}", "RUN_DEADLINE_S": "-1"},
        {"REQUEST_CONFIG": "{}", "STORAGE_PROVIDER": "azure"},
    ],
)
def test_a_broken_environment_is_a_configuration_error(environ):
    with pytest.raises(ConfigError):
        load_config(environ)


@pytest.mark.parametrize("provider, expected", [(None, "gcs"), ("", "gcs"), ("s3", "s3")])
def test_the_storage_provider_defaults_to_gcs(provider, expected):
    environ = {"REQUEST_CONFIG": "{}"}
    if provider is not None:
        environ["STORAGE_PROVIDER"] = provider
    assert load_config(environ).storage_provider == expected


def test_the_bucket_picks_the_store_and_the_provider_picks_the_cloud(tmp_path):
    bucket_job = {
        "REQUEST_CONFIG": "{}", "GCLOUD_BUCKET": "b", "POOL_FILES": "p.json", "RESULTS_PATH": "r",
        "JOB_ID": "7", "API_HOST": "https://api", "FINALIZE_TOKEN": "t",
    }
    assert isinstance(open_store(load_config(bucket_job)), GcsStore)
    assert isinstance(open_store(load_config({**bucket_job, "STORAGE_PROVIDER": "s3"})), S3Store)
    local = load_config({"REQUEST_CONFIG": "{}", "STORAGE_PROVIDER": "s3"}, cwd=tmp_path)
    assert isinstance(open_store(local), LocalStore)


# -- local storage -------------------------------------------------------


def test_local_storage_refuses_to_overwrite_with_if_absent_and_to_escape_its_root(tmp_path):
    store = LocalStore(tmp_path)
    assert store.write_bytes("a/b.json", b"1", if_absent=True)
    assert not store.write_bytes("a/b.json", b"2", if_absent=True)
    assert store.read_bytes("a/b.json") == b"1"
    assert store.list("a") == ["a/b.json"]
    with pytest.raises(StorageError):
        store.read_bytes("../outside.json")


# -- S3 storage ----------------------------------------------------------


def _s3_client():
    return boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")


def test_s3_storage_reads_an_object_and_reports_a_missing_one():
    client = _s3_client()
    store = S3Store("b", client=client)
    with Stubber(client) as stub:
        stub.add_response("get_object", {"Body": StreamingBody(io.BytesIO(b"1"), 1)}, {"Bucket": "b", "Key": "a.json"})
        stub.add_client_error(
            "get_object", "NoSuchKey", http_status_code=404, expected_params={"Bucket": "b", "Key": "gone.json"}
        )
        assert store.read_bytes("a.json") == b"1"
        with pytest.raises(StorageError, match="s3://b/gone.json"):
            store.read_bytes("gone.json")


def test_s3_storage_writes_if_absent_and_returns_false_when_s3_answers_412():
    client = _s3_client()
    store = S3Store("b", client=client)
    plain = {"Bucket": "b", "Key": "c/1.json", "Body": b"1", "ContentType": "application/json"}
    conditional = {**plain, "IfNoneMatch": "*"}
    with Stubber(client) as stub:
        stub.add_response("put_object", {}, plain)
        stub.add_response("put_object", {}, conditional)
        stub.add_client_error("put_object", "PreconditionFailed", http_status_code=412, expected_params=conditional)
        stub.add_client_error("put_object", "AccessDenied", http_status_code=403, expected_params=conditional)
        assert store.write_bytes("c/1.json", b"1")
        assert store.write_bytes("c/1.json", b"1", if_absent=True)
        assert not store.write_bytes("c/1.json", b"1", if_absent=True)
        with pytest.raises(StorageError, match="s3://b/c/1.json"):
            store.write_bytes("c/1.json", b"1", if_absent=True)


def test_s3_storage_lists_every_page_of_a_prefix():
    client = _s3_client()
    store = S3Store("b", client=client)
    with Stubber(client) as stub:
        stub.add_response(
            "list_objects_v2",
            {"Contents": [{"Key": "r/b.json"}], "IsTruncated": True, "NextContinuationToken": "t"},
            {"Bucket": "b", "Prefix": "r"},
        )
        stub.add_response(
            "list_objects_v2",
            {"Contents": [{"Key": "r/a.json"}], "IsTruncated": False},
            {"Bucket": "b", "Prefix": "r", "ContinuationToken": "t"},
        )
        stub.add_response("list_objects_v2", {"KeyCount": 0, "IsTruncated": False}, {"Bucket": "b", "Prefix": "none"})
        assert store.list("r") == ["r/a.json", "r/b.json"]
        assert store.list("none") == []
