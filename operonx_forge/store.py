"""Object storage. R2 (any S3-compatible service) for real use; a local directory for tests and `--local`.

Pods never get these credentials: they get presigned URLs (file:// URLs for the local store).
"""
from __future__ import annotations

import os
import threading
import shutil
from pathlib import Path
from typing import Protocol

PRESIGN_MAX_S = 7 * 24 * 3600  # SigV4 limit


class Store(Protocol):
    name: str

    def get_bytes(self, key: str) -> bytes | None: ...
    def get_range(self, key: str, start: int) -> bytes: ...
    def put_bytes(self, key: str, data: bytes, if_absent: bool = False) -> bool: ...
    def list(self, prefix: str) -> list[tuple[str, int]]: ...
    def list_dirs(self, prefix: str) -> list[str]: ...
    def delete(self, keys: list[str]) -> None: ...
    def copy(self, src: str, dst: str) -> None: ...
    def presign_get(self, key: str, ttl_s: int) -> str: ...
    def presign_put(self, key: str, ttl_s: int) -> str: ...


class S3Store:
    def __init__(self, endpoint: str, key_id: str, secret: str, bucket: str, name: str = "r2"):
        import boto3
        from botocore.config import Config
        self.bucket, self.name = bucket, name
        self.s3 = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key_id, aws_secret_access_key=secret,
                               region_name="auto", config=Config(retries={"max_attempts": 8, "mode": "standard"}, max_pool_connections=32,
                                                                 signature_version="s3v4"))

    @classmethod
    def r2(cls, settings) -> "S3Store":
        settings.need("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
        return cls(f"https://{settings.get('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com", settings.get("R2_ACCESS_KEY_ID"),
                   settings.get("R2_SECRET_ACCESS_KEY"), settings.get("R2_BUCKET"), name=f"r2://{settings.get('R2_BUCKET')}")

    @staticmethod
    def _code(e) -> str:
        return str(getattr(e, "response", {}).get("Error", {}).get("Code", ""))

    def get_bytes(self, key):
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def get_range(self, key, start):
        from botocore.exceptions import ClientError
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key, Range=f"bytes={start}-")["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return b""
        except ClientError as e:
            if self._code(e) in ("InvalidRange", "416"):
                return b""
            raise

    def put_bytes(self, key, data, if_absent=False):
        from botocore.exceptions import ClientError
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, **({"IfNoneMatch": "*"} if if_absent else {}))
            return True
        except ClientError as e:
            if if_absent and self._code(e) in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                return False
            raise

    def list(self, prefix):
        out = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            out += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
        return out

    def list_dirs(self, prefix):
        out = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
            out += [p["Prefix"][len(prefix):].rstrip("/") for p in page.get("CommonPrefixes", [])]
        return out

    def delete(self, keys):
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})

    def copy(self, src, dst):
        self.s3.copy_object(Bucket=self.bucket, Key=dst, CopySource={"Bucket": self.bucket, "Key": src})

    def presign_get(self, key, ttl_s):
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                              ExpiresIn=min(int(ttl_s), PRESIGN_MAX_S))

    def presign_put(self, key, ttl_s):
        return self.s3.generate_presigned_url("put_object", Params={"Bucket": self.bucket, "Key": key},
                                              ExpiresIn=min(int(ttl_s), PRESIGN_MAX_S))


class DirStore:
    """The same layout in a local directory. Presigned URLs are file:// URLs."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = f"dir://{self.root}"

    def _p(self, key: str) -> Path:
        parts = [x for x in key.split("/") if x]
        if not parts or any(x in (".", "..") or ":" in x or "\\" in x for x in parts):
            raise ValueError(f"bad key {key!r}")
        return self.root.joinpath(*parts)

    def get_bytes(self, key):
        p = self._p(key)
        return p.read_bytes() if p.is_file() else None

    def get_range(self, key, start):
        p = self._p(key)
        if not p.is_file():
            return b""
        with open(p, "rb") as f:
            f.seek(start)
            return f.read()

    def put_bytes(self, key, data, if_absent=False):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        if if_absent:
            try:
                with open(p, "xb") as f:
                    f.write(data)
                return True
            except FileExistsError:
                return False
        tmp = p.with_name(f"{p.name}.{os.getpid()}-{threading.get_ident()}.tmp")  # unique: two writers of one key never share it
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return True

    def list(self, prefix):
        out = []
        for p in self.root.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                key = p.relative_to(self.root).as_posix()
                if key.startswith(prefix):
                    out.append((key, p.stat().st_size))
        return sorted(out)

    def list_dirs(self, prefix):
        base = self._p(prefix) if prefix else self.root
        if not prefix.endswith("/") and prefix:
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []

    def delete(self, keys):
        for k in keys:
            self._p(k).unlink(missing_ok=True)

    def copy(self, src, dst):
        d = self._p(dst)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._p(src), d)

    def presign_get(self, key, ttl_s):
        return self._p(key).as_uri()

    def presign_put(self, key, ttl_s):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p.as_uri()
