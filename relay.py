"""Read and verify executable attachments relayed from an announcement channel."""

import hashlib
import json
import re
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_SIZE = 64 * 1024 * 1024
ATTACHMENT = re.compile(r"darner[ \t]*\.exe", re.IGNORECASE)
SHA_LINE = re.compile(r"\bdarner\.exe\W+SHA-?256\W+([0-9a-f]{64})(?![0-9a-f])", re.IGNORECASE)


def release_digest(body):
    hashes = {value.lower() for value in SHA_LINE.findall(body)}
    return hashes.pop() if len(hashes) == 1 else None


def message_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{15,22}", value)


def origin(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port:
        raise ValueError("Invalid relay endpoint")
    return parsed.hostname


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class MediaRedirect(HTTPRedirectHandler):
    def __init__(self, hosts):
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if origin(newurl) not in self.hosts:
            raise ValueError("Unexpected attachment redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Relay:
    def __init__(self, setting):
        self.api = setting["api"].rstrip("/")
        self.api_host = origin(self.api)
        self.media_hosts = set(setting["media_hosts"])
        self.release_prefix = setting["release_prefix"].rstrip("/") + "/"
        origin(self.release_prefix)
        self.token = setting["token"]
        self.channel = setting["channel"]
        self.source_channel = setting["source_channel"]
        self.source_guild = setting["source_guild"]
        if not self.token or not all(message_id(value) for value in (self.channel, self.source_channel, self.source_guild)):
            raise ValueError("Invalid release relay configuration")

    def get_messages(self, suffix):
        endpoint = f"{self.api}/v1/channels/{self.channel}/messages{suffix}"
        request = Request(endpoint, headers={"User-Agent": "Release-Mirror/1", "Accept": "application/json"})
        request.add_unredirected_header("Authorization", "Bot " + self.token)
        try:
            with build_opener(NoRedirect()).open(request, timeout=15) as response:
                return json.load(response)
        except (URLError, OSError) as exc:
            detail = f" ({exc.code})" if hasattr(exc, "code") else ""
            raise RuntimeError(f"Could not read the release relay{detail}") from None

    def attachments(self, tag, message):
        source = message.get("message_reference") or {}
        flags = message.get("flags", 0)
        if (
            message.get("channel_id") != self.channel
            or source.get("channel_id") != self.source_channel
            or source.get("guild_id") not in (None, self.source_guild)
            or not message_id(source.get("message_id"))
            or not message_id(message.get("id"))
            or flags & 8
        ):
            return

        snapshots = message.get("message_snapshots") or []
        if source.get("type") == 1 and source.get("guild_id") == self.source_guild:
            # Fluxer puts the original announcement and attachment inside the forward.
            bodies = [snapshot.get("message") or snapshot for snapshot in snapshots]
        elif message.get("webhook_id") and flags & 2:
            bodies = [message]
        else:
            return

        version = re.compile(r"(?<![\w.-])" + re.escape(tag) + r"(?![\w.-])")
        link = "(?i:" + re.escape(self.release_prefix) + ")" + re.escape(tag)
        for body in bodies:
            text = body.get("content") or ""
            links_release = re.search(link + r"(?=$|[\s>?&#)\]])", text)
            if not links_release and (body is message or not version.search(text)):
                continue
            for attachment in body.get("attachments") or []:
                name = attachment.get("filename") or ""
                if (
                    (ATTACHMENT.fullmatch(name) or name.casefold() == f"darner.{tag}.exe".casefold())
                    and message_id(attachment.get("id"))
                    and type(attachment.get("size")) is int
                    and 0 < attachment["size"] <= MAX_SIZE
                ):
                    yield attachment

    def verify(self, attachment, sha):
        url = attachment["url"]
        host = origin(url)
        if host not in self.media_hosts | {self.api_host}:
            raise ValueError("Unexpected executable attachment host")
        request = Request(url, headers={"User-Agent": "Release-Mirror/1"})
        if host == self.api_host:
            # Never forward the bot credential to the redirect destination.
            request.add_unredirected_header("Authorization", "Bot " + self.token)
        try:
            with build_opener(MediaRedirect(self.media_hosts)).open(request, timeout=45) as response:
                data = response.read(attachment["size"] + 1)
        except (URLError, OSError):
            raise RuntimeError("Could not retrieve the executable attachment") from None
        if not data.startswith(b"MZ") or len(data) != attachment["size"] or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Executable does not match the published checksum and size")
        return data

    def download(self, record, asset):
        checksum = release_digest(record["body"])
        locator = asset["message"]
        if not checksum or asset.get("sha256") != checksum or not message_id(locator.get("id")):
            raise ValueError("Invalid verified attachment record")
        message = self.get_messages("/" + locator["id"])
        for attachment in self.attachments(record["tag"], message):
            if attachment["id"] == locator.get("attachment") and attachment["size"] == asset["size"]:
                return self.verify(attachment, checksum)
        raise ValueError("Verified announcement attachment is no longer available")

    def discover(self, records, previous):
        old = {entry["tag"]: entry for entry in previous}
        pending = []
        for record in records:
            checksum = release_digest(record["body"])
            if not checksum or any(item["name"].casefold() == "darner.exe" for item in record["assets"]):
                continue
            cached = next((
                item for item in old.get(record["tag"], {}).get("assets", [])
                if item.get("message") and item["sha256"] == checksum
            ), None)
            if cached:
                record["assets"].append(cached)
            else:
                pending.append((record, checksum))
        if not pending:
            return

        messages = self.get_messages("?limit=100")
        for record, checksum in pending:
            accepted = False
            for message in messages:
                for attachment in self.attachments(record["tag"], message):
                    try:
                        self.verify(attachment, checksum)
                    except (ValueError, RuntimeError):
                        print(f"Skipped an unverified attachment for {record['tag']}")
                        continue
                    record["assets"].append({
                        "name": "darner.exe", "size": attachment["size"], "sha256": checksum,
                        "message": {"id": message["id"], "attachment": attachment["id"]},
                    })
                    print(f"Verified the announcement executable for {record['tag']}")
                    accepted = True
                    break
                if accepted:
                    break
