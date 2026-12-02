# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3>=1.34"]
# ///
"""Check that Forge can reach your Cloudflare R2 bucket.

Reads R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY and R2_BUCKET from
the project's .env (or the environment), then uploads a test file, lists it, downloads
it, compares the bytes and deletes it.

    uv run scripts/r2_check.py              # 1 MB test file
    uv run scripts/r2_check.py --mb 200     # bigger file: also measures speed and tests multipart
    uv run scripts/r2_check.py --keep       # leave the file in the bucket to look at in the dashboard
"""

import argparse
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
NEEDED = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"]


def load_env() -> dict:
    values = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                values[key.strip()] = val.strip().strip('"').strip("'")
    for key in NEEDED:
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values


def step(msg: str) -> None:
    print(f"  {msg} ...", end=" ", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=int, default=1, help="test file size in MB")
    parser.add_argument("--keep", action="store_true", help="don't delete the test file")
    args = parser.parse_args()

    env = load_env()
    missing = [k for k in NEEDED if not env.get(k)]
    if missing:
        print(f"Missing in {ENV_FILE}: {', '.join(missing)}")
        return 1

    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import ClientError, EndpointConnectionError

    endpoint = f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    bucket = env["R2_BUCKET"]
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=env["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )
    print(f"R2 endpoint: {endpoint}\nBucket:      {bucket}\n")

    data = os.urandom(args.mb * 1024 * 1024)
    digest = hashlib.sha256(data).hexdigest()
    key = f"forge-check/test-{int(time.time())}.bin"
    tmp_dir = Path(tempfile.mkdtemp(prefix="forge-r2-"))
    tmp_up = tmp_dir / "upload.bin"
    tmp_down = tmp_dir / "download.bin"
    tmp_up.write_bytes(data)
    transfer = TransferConfig(multipart_threshold=64 * 1024 * 1024, multipart_chunksize=64 * 1024 * 1024)

    try:
        step("1. reach the bucket")
        s3.list_objects_v2(Bucket=bucket, MaxKeys=1)  # works with a bucket-scoped object token
        print("ok")

        step(f"2. upload {args.mb} MB")
        t0 = time.perf_counter()
        s3.upload_file(str(tmp_up), bucket, key, Config=transfer)
        up_s = time.perf_counter() - t0
        print(f"ok  ({up_s:.1f}s, {args.mb / up_s:.1f} MB/s)")

        step("3. list it")
        listed = s3.list_objects_v2(Bucket=bucket, Prefix="forge-check/")
        assert any(o["Key"] == key for o in listed.get("Contents", [])), "uploaded file not in listing"
        print("ok")

        step("4. download and compare")
        t0 = time.perf_counter()
        s3.download_file(bucket, key, str(tmp_down), Config=transfer)
        down_s = time.perf_counter() - t0
        same = hashlib.sha256(tmp_down.read_bytes()).hexdigest() == digest
        if not same:
            raise AssertionError("downloaded bytes differ from uploaded bytes")
        print(f"ok  ({down_s:.1f}s, {args.mb / down_s:.1f} MB/s, sha256 matches)")

        if args.keep:
            print(f"  5. kept s3://{bucket}/{key}")
        else:
            step("5. delete it")
            s3.delete_object(Bucket=bucket, Key=key)
            print("ok")
    except EndpointConnectionError:
        print(f"FAILED\nCan't reach {endpoint}. Check R2_ACCOUNT_ID and your network.")
        return 1
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "?")
        hint = {
            "403": "The key is wrong, or the token has no access to this bucket (use 'Object Read & Write').",
            "AccessDenied": "The token has no access to this bucket (use 'Object Read & Write').",
            "InvalidAccessKeyId": "R2_ACCESS_KEY_ID is wrong.",
            "SignatureDoesNotMatch": "R2_SECRET_ACCESS_KEY is wrong.",
            "404": f"No bucket named '{bucket}' in this account. Check R2_BUCKET.",
            "NoSuchBucket": f"No bucket named '{bucket}' in this account. Check R2_BUCKET.",
        }.get(code, "")
        print(f"FAILED\n{code}: {e}\n{hint}")
        return 1
    except AssertionError as e:
        print(f"FAILED\n{e}")
        return 1
    finally:
        tmp_up.unlink(missing_ok=True)
        tmp_down.unlink(missing_ok=True)
        tmp_dir.rmdir()

    print("\nR2 works. Forge can use this bucket.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
