"""The registry: named, versioned artifacts (models, adapters, datasets, files) in the store.

    registry/_index/<name>/<v:06d>.json   manifest (immutable)
    registry/_alias/<name>/<alias>.json   {"version": v} (mutable pointer, e.g. prod)
    registry/blobs/<name>/<source>/part-NNN   the chunked tar the manifest points at
"""
from __future__ import annotations

import json
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .remote import runner
from .snapshot import content_hash
from .spec import MODEL_KINDS, NAME_RE, OUTPUT_KINDS, Ref, SpecError

ALIAS_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
URL_TTL_S = 6 * 3600
MAX_CHUNKS = 64  # 64 GiB per artifact at 1 GiB chunks


class Registry:
    def __init__(self, store):
        self.store = store
        # a manifest is written once (if_absent) and never changed or deleted, so its bytes are cached for good
        self._manifests: dict[tuple[str, int], bytes] = {}

    # --- reading

    def names(self) -> list[str]:
        return self.store.list_dirs("registry/_index/")

    def versions(self, name: str) -> list[int]:
        out = []
        for key, _ in self.store.list(f"registry/_index/{name}/"):
            stem = key.rsplit("/", 1)[-1].removesuffix(".json")
            if stem.isdigit():
                out.append(int(stem))
        return sorted(out)

    def manifest(self, name: str, version: int) -> dict:
        data = self._manifests.get((name, version))
        if data is None:
            data = self.store.get_bytes(f"registry/_index/{name}/{version:06d}.json")
            if data is None:
                raise SpecError(f"{name}@{version} does not exist")
            self._manifests[(name, version)] = data
        return json.loads(data)  # a fresh dict each time: callers trim it

    def aliases(self, name: str) -> dict[str, int]:
        out = {}
        for key, _ in self.store.list(f"registry/_alias/{name}/"):
            data = self.store.get_bytes(key)
            if data:
                out[key.rsplit("/", 1)[-1].removesuffix(".json")] = json.loads(data)["version"]
        return out

    def resolve(self, ref: Ref | str) -> dict:
        """The manifest a model:// or dataset:// ref points at (@N, @latest or @alias; no @ = latest)."""
        ref = Ref.parse(ref) if isinstance(ref, str) else ref
        name, want = ref.target, ref.version or "latest"
        if want.isdigit():
            m = self.manifest(name, int(want))
        elif want == "latest":
            vs = self.versions(name)
            if not vs:
                raise SpecError(f"nothing registered under {name!r}")
            m = self.manifest(name, vs[-1])
        else:
            data = self.store.get_bytes(f"registry/_alias/{name}/{want}.json")
            if data is None:
                raise SpecError(f"{name} has no alias {want!r}")
            m = self.manifest(name, json.loads(data)["version"])
        if ref.scheme == "model" and m["kind"] not in MODEL_KINDS:
            raise SpecError(f"{name}@{m['version']} is a {m['kind']}, not a model: use dataset://")
        if ref.scheme == "dataset" and m["kind"] != "dataset":
            raise SpecError(f"{name}@{m['version']} is a {m['kind']}: use model://")
        return m

    def chunk_keys(self, m: dict) -> list[str]:
        return [f"{m['prefix']}part-{i:03d}" for i in range(m["chunks"])]

    def chunk_urls(self, m: dict, ttl_s: int = URL_TTL_S) -> list[str]:
        return [self.store.presign_get(k, ttl_s) for k in self.chunk_keys(m)]

    def latest(self) -> list[dict]:
        """One summary per name: latest version, kind, size, aliases."""
        def one(name):
            vs = self.versions(name)
            if not vs:
                return None
            m = self.manifest(name, vs[-1])
            return {"name": name, "latest": vs[-1], "versions": len(vs), "kind": m["kind"], "bytes": m["bytes"],
                    "created_at": m["created_at"]}

        names = self.names()
        if not names:
            return []
        # every name at once, aliases beside versions: each store call is a round trip (~350 ms to R2)
        with ThreadPoolExecutor(min(32, 2 * len(names))) as ex:
            aliases = {n: ex.submit(self.aliases, n) for n in names}
            rows = list(ex.map(one, names))
        return [r | {"aliases": aliases[r["name"]].result()} for r in rows if r]

    # --- writing

    def register(self, *, name: str, kind: str, index: dict, src_keys: list[str], source: str,
                 lineage: dict | None = None, base: str | None = None, metrics: dict | None = None) -> int:
        """Copy the chunks into the registry (server-side copy) and allocate the next version. Returns it."""
        if not NAME_RE.match(name) or kind not in OUTPUT_KINDS:
            raise SpecError(f"bad registry name or kind: {name!r} {kind!r}")
        prefix = f"registry/blobs/{name}/{source}/"
        for i, key in enumerate(src_keys):
            self.store.copy(key, f"{prefix}part-{i:03d}")
        manifest = {
            "name": name, "kind": kind, "created_at": time.time(), "content_sha": files_hash(index["files"]),
            "bytes": index["bytes"], "chunks": len(src_keys), "prefix": prefix, "files": index["files"],
            "single": index.get("single"), "meta": index.get("meta") or {}, "metrics": metrics or {},
            "base": base, "lineage": lineage or {},
        }
        return self._allocate(name, manifest)

    def _allocate(self, name: str, manifest: dict) -> int:
        for _ in range(20):
            vs = self.versions(name)
            v = (vs[-1] if vs else 0) + 1
            manifest["version"] = v
            if self.store.put_bytes(f"registry/_index/{name}/{v:06d}.json", json.dumps(manifest, indent=1).encode(), if_absent=True):
                return v
            time.sleep(0.5)  # someone else took v: re-read and try the next one
        raise RuntimeError(f"could not allocate a version for {name}")

    def tag(self, name: str, version: int, alias: str) -> None:
        if not ALIAS_RE.match(alias) or alias == "latest":
            raise SpecError(f"bad alias {alias!r} (lowercase, starts with a letter, not 'latest')")
        self.manifest(name, version)  # must exist
        self.store.put_bytes(f"registry/_alias/{name}/{alias}.json", json.dumps({"version": version, "at": time.time()}).encode())

    def untag(self, name: str, alias: str) -> None:
        self.store.delete([f"registry/_alias/{name}/{alias}.json"])

    def push(self, path: Path, name: str, kind: str = "dataset", meta: dict | None = None,
             base: str | None = None) -> tuple[int, bool]:
        """Upload a local file or directory as a new version. (version, created): an unchanged upload of the
        latest version's content returns that version and uploads nothing."""
        path = Path(path)
        if not path.exists():
            raise SpecError(f"{path} does not exist")
        if kind not in OUTPUT_KINDS:
            raise SpecError(f"kind must be one of {', '.join(OUTPUT_KINDS)}")
        err = runner.validate(kind, path)
        if err:
            raise SpecError(f"{path} is not a valid {kind}: {err}")
        vs = self.versions(name)
        sha = content_hash(path)
        source = f"push-{sha[:16]}"
        if vs:
            last = self.manifest(name, vs[-1])
            if last["prefix"].endswith(f"/{source}/"):
                return vs[-1], False
        prefix = f"registry/blobs/{name}/{source}/"
        urls = [self.store.presign_put(f"{prefix}part-{i:03d}", URL_TTL_S) for i in range(MAX_CHUNKS)]
        with tempfile.TemporaryDirectory() as tmp:
            index = runner.pack(path, urls, Path(tmp))
        index["meta"] = meta or {}
        manifest = {
            "name": name, "kind": kind, "created_at": time.time(), "content_sha": files_hash(index["files"]),
            "bytes": index["bytes"], "chunks": index["chunks"], "prefix": prefix, "files": index["files"],
            "single": index.get("single"), "meta": index["meta"], "metrics": {}, "base": base,
            "lineage": {"pushed_from": str(path.resolve()), "content_hash": sha},
        }
        return self._allocate(name, manifest), True

    def pull(self, ref: Ref | str, dest: Path) -> dict:
        m = self.resolve(ref)
        runner.unpack(self.chunk_urls(m), Path(dest))
        return m


def files_hash(files: list[dict]) -> str:
    import hashlib
    h = hashlib.sha256()
    for f in sorted(files, key=lambda f: f["path"]):
        h.update(f"{f['path']}\0{f['sha256']}\n".encode())
    return h.hexdigest()[:32]
