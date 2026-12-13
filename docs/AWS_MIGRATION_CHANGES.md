# AWS Migration: Runner Changes

Every change made to `balsam-eval` for the AWS migration. The overall design, the live installation and the runbook are in the backend repository's `documentation/AWS_MIGRATION.md`.

- Branch: `feature/aws-migration`, from `feature/decision-eval`, which is fully merged into `dev`; the pull request targets `dev`.
- Size: 3 commits (plus the one adding this document), 19 files, 486 lines added and 85 removed.
- Behaviour on Google Cloud: unchanged. Without `STORAGE_PROVIDER`, both runners use Cloud Storage as before, so images built from this branch still run under Cloud Build.

## Why the runners changed

On AWS the runners run on CodeBuild and their files live in S3. The backend now starts AWS builds with `STORAGE_PROVIDER=s3`, and the runners need to read pool files and media and write results and decision run files through S3 when it does. The bucket name still arrives in `GCLOUD_BUCKET` on both clouds, so old and new images stay interchangeable.

## Commits

| # | Commit    | Subject                                                                                                                       |
| - | --------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 1 | `59e7cbb` | moves boto3 into the core dependencies, so a runner on CodeBuild can reach S3 without the aws extra                           |
| 2 | `cfcac15` | reads pool files and media and writes results through S3 or Cloud Storage as STORAGE_PROVIDER picks, keeping Cloud Storage the default |
| 3 | `822b56f` | adds an S3 object store for the decision runner, writing if-absent with IfNoneMatch, so it runs on CodeBuild as it does on Cloud Build |

## Evaluation runner (repository root)

### Dependencies

**`pyproject.toml`** moves `boto3~=1.43.80` from the `aws` extra into the core dependencies. The `aws` extra is removed and `all-adapters` no longer lists boto3. **`uv.lock`** was refreshed. `google-cloud-storage` stays.

### Configuration

**`src/core/config.py`**:

- `EvalConfig.storage_provider` comes from `STORAGE_PROVIDER` and defaults to `gcs`.
- `validate_remote()` refuses any value other than `gcs` or `s3`. The check sits there, not in `from_env`, so the runner can still rebuild its config to report a failure.
- A comment notes that `GCLOUD_BUCKET` names the bucket on both clouds.

### Storage helpers

**`src/core/helpers.py`**:

- `storage_client(provider)` returns a boto3 S3 client or a Cloud Storage client, built from the platform's default credentials (the CodeBuild role on AWS).
- `object_uri(provider, bucket, path)` formats `s3://` or `gs://` for logs.
- `download_object(client, provider, bucket, path, dest)` downloads one object with either client.
- `download_pool_file_from_gcs` became `download_pool_file`, and `upload_result_file_to_gcs` became `upload_result_file`. Both take `provider`. Results are uploaded as `application/json; charset=utf-8` on both clouds. The old names were removed rather than aliased.

**`src/core/common.py`**:

- Media references may be `gs://` or `s3://`. Either way the bucket must match `GCLOUD_BUCKET`, and the object must sit under `MEDIA_OBJECT_PREFIX`.
- Media is downloaded through the active provider's client, created lazily on first use.
- `copy_images_to_temp` and `copy_audio_to_temp` take `provider`.
- Error messages no longer say "GCS".
- `copy_metrics_combined_to_temp` falls back to `src/metrics_combined.py` next to the installed package when the current working directory is not `/app` (CodeBuild `NO_SOURCE` builds and Cloud Build `/workspace` runs execute `/app/run.py` from outside `/app`), matching `copy_multimodal_utils_to_temp`.

**`run.py`** passes `config.storage_provider` to the pool download, the media copies and the result upload, and its docstring describes both build services.

## Decision runner (`decision/`)

### Dependencies

**`decision/pyproject.toml`** adds `boto3>=1.43.80,<1.44`. **`decision/uv.lock`** was refreshed.

### Configuration

**`decision/decisioneval/remote/config.py`**:

- `RemoteConfig.storage_provider` comes from `STORAGE_PROVIDER` (default `gcs`). Any other value raises `ConfigError`.
- `uses_gcs` became `uses_bucket`, since a bucket may now be on either cloud. Private addresses stay allowed only for local runs, which use no bucket.

### Storage

**`decision/decisioneval/remote/storage.py`** adds **`S3Store`** next to `GcsStore`, with the same interface:

- `read_bytes`: `get_object`.
- `write_bytes(..., if_absent=True)`: `put_object` with `IfNoneMatch="*"`. A `412 PreconditionFailed` returns False (already written), like a failed `if_generation_match=0` on Cloud Storage. Results are written as `application/json`.
- `list(prefix)`: pages through `list_objects_v2`, returning sorted keys.
- boto3 is imported lazily, so a local run never loads it.
- Errors become `StorageError` with the `s3://` path.

`_is_precondition_failure` also recognises botocore's error shape.

**`decision/decisioneval/remote/runner.py`**: `open_store` returns `LocalStore` without a bucket, `S3Store` when `STORAGE_PROVIDER=s3`, and `GcsStore` otherwise.

## Documentation

`README.md` and `decision/README.md` describe `STORAGE_PROVIDER` and both build services. The root README's "Operating modes" section still mentions only `gs://` paths in places.

## Tests

New and updated tests use stubs and fakes; no new test dependency was added:

- **Config and helpers:** `tests/test_config_and_helpers.py` covers the provider setting and its validation, and S3 and GCS downloads and uploads.
- **Media references:** `tests/test_core_common.py` and `tests/test_coverage_edges.py` cover `s3://` media references, bucket and prefix checks, and S3 media downloads.
- **Runner:** `tests/test_runner.py` and `tests/test_final_coverage_edges.py` were updated for the renamed helpers and the provider argument.
- **Decision store:** `decision/tests/test_remote_inputs.py` covers `S3Store` reads, if-absent writes (including a 412), paginated listing, store selection and the provider setting.

Results:

- 767 tests pass at the root (755 before).
- 468 pass and 1 is skipped in `decision/` (460 before).
- `mypy src` reports the 4 errors that already existed in `src/adapters/chat/anthropic.py`.

## Images

`Dockerfile` and `decision/Dockerfile` are unchanged. On AWS the backend's `infra/aws/scripts/push-runners.sh` builds them for `linux/amd64` and pushes them to:

- `benchmarks/evaluation-runner:latest`, about 317 MB compressed;
- `benchmarks/decision-eval-runner:latest`, about 70 MB compressed.

CodeBuild runs the command the backend names (the same as each image's `CMD`) and keeps the image's `PATH`. A live smoke build confirmed this: it imported boto3 from `/opt/venv`, read an injected secret and wrote to S3.

## Notes

- **Write races:** S3 can answer `409 ConditionalRequestConflict` when two conditional writes to one key race. That is surfaced as a `StorageError`. One runner per job means it doesn't happen in practice.
- **Region:** botocore reads its region from `AWS_DEFAULT_REGION`, which CodeBuild sets.
- **Build files:** `cloudbuild.yaml`, `cloudbuild-dev.yaml` and `decision/cloudbuild-dev.yaml` are kept for Google Cloud.
- **Not yet run live:** a decision-model evaluation on CodeBuild. The decision image declares a non-root `runner` user, but CodeBuild runs build commands as root, so the first live decision run should be watched.
