"""Client for the official PC1 motion-management HTTP API (document: 动作管理功能).

Safety: a Client is DRY-RUN unless created with live=True; a dry-run call only returns the
request it would have made.  The development tooling never creates a live client.

UNCONFIRMED by the document (待确认, deliberately NOT assumed here):
  1. The internal layout of the uploaded SMPL .npz (keys / shapes / fps).  This module uploads
     the bytes of a file you give it and never builds one.
  2. How the path returned by /upload (…/data/.upload_cache/<prefix>_x.npz) maps to the
     episode_path for /replay (document example: /unitree/data/robot_data_collector/<prefix>_x.npz).
     replay_path_for_name() applies the document's formula, but you must confirm it with /list.

Success rule (document): HTTP 200 AND body code == "OK"; business failures are also HTTP 200.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from .spec import DEFAULT_BASE_URL, ERROR_CODES, HTTP_ENDPOINTS, REPLAY_PATH_FILE_FMT

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.npz$")


class ApiError(RuntimeError):
    def __init__(self, code, error, http_status=200):
        super().__init__(f"{code}: {error} (HTTP {http_status})")
        self.code, self.error, self.http_status = code, error, http_status


def replay_path_for_name(filename):
    """Document formula for a user-uploaded file: /unitree/data/robot_data_collector/<filename>.npz."""
    return REPLAY_PATH_FILE_FMT.format(filename=os.path.basename(filename))


def check_status(body):
    """Raise ApiError unless the DataCollectStatus says OK.  Bodies without `code` (upload/list/delete) pass."""
    if isinstance(body, dict) and "code" in body and body["code"] != "OK":
        raise ApiError(body["code"], body.get("error", ""), 200)
    return body


class Client:
    def __init__(self, base_url=DEFAULT_BASE_URL, *, live=False, opener=None, timeout=10.0):
        self.base_url = base_url.rstrip("/")
        self.live = bool(live)
        self.opener = opener or urllib.request.urlopen
        self.timeout = timeout

    # -------------------------------------------------------------- transport
    def _request(self, key, params=None, data=None, suffix=""):
        method, path = HTTP_ENDPOINTS[key]
        url = self.base_url + path + suffix
        if params:
            url += "?" + urllib.parse.urlencode(params)
        if not self.live:
            return {"dry_run": True, "method": method, "url": url, "body_bytes": len(data or b"")}
        req = urllib.request.Request(url, data=data, method=method)
        try:
            with self.opener(req, timeout=self.timeout) as r:
                raw, status = r.read(), getattr(r, "status", 200)
        except urllib.error.HTTPError as e:           # 404 / 405 also carry code + error
            raw, status = e.read(), e.code
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            raise ApiError("ERR_BAD_RESPONSE", raw[:200].decode("utf-8", "replace"), status)
        if status != 200:
            raise ApiError(body.get("code", f"HTTP_{status}"), body.get("error", ""), status)
        return check_status(body)

    # -------------------------------------------------------------- endpoints
    def upload(self, npz_path):
        """curl -T file http://PC1/upload/  (stores only, does not replay)."""
        name = os.path.basename(npz_path)
        if not _SAFE_NAME.match(name):
            raise ValueError(f"unsafe upload name {name!r}: use [A-Za-z0-9._-] ending in .npz")
        with open(npz_path, "rb") as f:
            data = f.read()
        if not data:
            raise ValueError("refusing to upload an empty file")
        # document: `curl -T motion.npz ".../upload/"` -- curl appends the file name to a URL ending in '/'
        return self._request("upload", data=data, suffix=urllib.parse.quote(name))

    def replay(self, episode_path=None):
        """Omitting episode_path replays the most recent recording (document)."""
        return self._request("replay", params={"episode_path": episode_path} if episode_path else None)

    def stop_replay(self):
        return self._request("stop_replay")

    def list_files(self):
        return self._request("list")

    def delete(self, name):
        return self._request("delete", params={"name": name})

    def start_record(self):
        return self._request("start_record")

    def stop_record(self):
        return self._request("stop_record")


__all__ = ["Client", "ApiError", "check_status", "replay_path_for_name", "ERROR_CODES"]
