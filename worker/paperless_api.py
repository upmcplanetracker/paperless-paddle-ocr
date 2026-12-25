"""Every call to paperless-ngx: tags, documents, downloads and verified writes."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from typing import NoReturn
from urllib.parse import urlsplit

import requests

from worker import accounts, paddle_engine, runtime, tag_config
from worker.configuration import Config
from worker.paddle_engine import ModelKwargs, ModelTagConflictError
from worker.runtime import SHUTDOWN, PaperlessAuthError, UnexpectedResponseError, logger

HTTP_CONNECT_TIMEOUT = 10.0


class TimeoutSession(requests.Session):
    """A requests.Session that applies a default timeout to every request.

    requests has no session-wide timeout setting, so any call made without
    an explicit ``timeout=`` can block forever on a stalled server. Callers
    can still pass their own ``timeout=`` to override the default.
    """

    def __init__(self, timeout: float | tuple[float, float]) -> None:
        super().__init__()
        self.default_timeout = timeout

    def request(self, method, url, *args, **kwargs):
        kwargs.setdefault("timeout", self.default_timeout)
        return super().request(method, url, *args, **kwargs)

    def rebuild_method(self, prepared_request, response):
        """Refuse a redirect that would turn a write into a no-op.

        After a 301/302/303 requests drops the body, and mostly switches to
        GET. paperless answers that empty request with 200, so the update
        looked saved and the cached OCR text was deleted. 307/308 keep the
        method and the body and are still followed, but only on the same
        host: the body is a document's text, and requests drops the token on
        the way to another host, so that write could only fail there.
        """
        left_host = urlsplit(prepared_request.url).hostname != urlsplit(response.url).hostname
        if prepared_request.method not in ("GET", "HEAD", "OPTIONS") and (
            response.status_code in (301, 302, 303) or left_host
        ):
            raise UnexpectedResponseError(
                f"{prepared_request.method} {response.url} was redirected (HTTP {response.status_code} -> "
                f"{response.headers.get('Location', '?')}) and nothing was written; set PAPERLESS_BASE_URL "
                "to the final address"
            )
        super().rebuild_method(prepared_request, response)


SESSION = TimeoutSession((HTTP_CONNECT_TIMEOUT, Config.PAPERLESS_HTTP_TIMEOUT))

SESSION.verify = Config.PAPERLESS_VERIFY_SSL

SESSION.headers.update(
    {
        "Authorization": f"Token {Config.PAPERLESS_API_TOKEN}",
        "Content-Type": "application/json",
    }
)

_TAG_ID_CACHE: dict[str, int] = {}


def select_model_for_doc(tag_ids: list[int]) -> tuple[ModelKwargs | None, list[str]]:
    """Pick the model for a document from its OCR_TAG_MODELS tags.

    Returns ``(model_kwargs, matched_tag_names)``; ``model_kwargs`` is None
    when the document has no model tag, meaning the default model. Several
    tags that resolve to the same model are fine; tags that resolve to
    different models raise ModelTagConflictError rather than guessing.
    """
    tag_models = paddle_engine.get_tag_models()
    if not tag_models:
        return None, []
    doc_tags = set(tag_ids)
    matched = [name for name in tag_models if get_or_create_tag_id(name) in doc_tags]
    if not matched:
        return None, []
    if len({paddle_engine._model_key(tag_models[name]) for name in matched}) > 1:
        raise ModelTagConflictError(matched)
    return tag_models[matched[0]], matched


def resolve_ai_tag_id() -> int | None:
    """The AI tag's paperless ID (created if missing); None when AI OCR is off."""
    ai_tag = tag_config.ai_tag_name()
    return get_or_create_tag_id(ai_tag) if ai_tag else None


def resolve_ai_tag_ids() -> set[int]:
    """Paperless IDs of every AI tag (created if missing); empty when AI OCR is off."""
    return {i for i in (get_or_create_tag_id(name) for name in tag_config.ai_tag_names()) if i}


class AITagConflictError(ValueError):
    """A document carries AI tags that pick different models."""

    def __init__(self, tags: list[str]) -> None:
        super().__init__(f"AI tags pick different models: {', '.join(tags)}")
        self.tags = tags


def select_ai_model_for_doc(tag_ids: list[int]) -> tuple[str | None, list[str]]:
    """Pick the LLM model for a document from its routed AI tags.

    Returns ``(model, matched_tag_names)``; ``model`` is None when only the
    plain AI tag matched (use AI_OCR_MODEL). Routed tags that name different
    models raise AITagConflictError rather than guessing.
    """
    routed = tag_config.ai_tag_models()
    doc_tags = set(tag_ids)
    matched = [name for name in routed if get_or_create_tag_id(name) in doc_tags]
    if not matched:
        return None, []
    if len({routed[name] for name in matched}) > 1:
        raise AITagConflictError(matched)
    return routed[matched[0]], matched


def get_tag_ids_from_doc(doc: dict) -> list[int]:
    ids = []
    for t in doc.get("tags") or []:
        if isinstance(t, dict) and "id" in t:
            ids.append(t["id"])
        elif isinstance(t, int):
            ids.append(t)
        elif isinstance(t, str) and t.isdigit():
            ids.append(int(t))
    return ids


def _is_id(value: object) -> bool:
    """True for a paperless object ID (an int, but not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _json_dict(resp: requests.Response, what: str) -> dict:
    """Decode a JSON object body, or raise UnexpectedResponseError.

    A non-JSON body already raises requests' JSONDecodeError (also a
    RequestException); this adds the "it's JSON, but not an object" case.
    """
    data = resp.json()
    if not isinstance(data, dict):
        raise UnexpectedResponseError(f"{what}: expected a JSON object, got {type(data).__name__}")
    return data


def parse_tag_ids_strict(doc: dict, what: str) -> list[int]:
    """Tag IDs from a document body that will be written back to paperless.

    Unlike ``get_tag_ids_from_doc`` this refuses to guess: a missing ``tags``
    key or an entry it can't read raises UnexpectedResponseError. Dropping
    one silently would make the next PATCH (which sends the whole tag list)
    delete the user's tags.
    """
    tags = doc.get("tags")
    if not isinstance(tags, list):
        raise UnexpectedResponseError(f"{what}: 'tags' is missing or not a list")
    ids: list[int] = []
    for tag in tags:
        if _is_id(tag):
            ids.append(tag)
        elif isinstance(tag, str) and tag.isdigit():
            ids.append(int(tag))
        elif isinstance(tag, dict) and _is_id(tag.get("id")):
            ids.append(tag["id"])
        else:
            raise UnexpectedResponseError(f"{what}: unreadable tag entry {tag!r}")
    return ids


def get_or_create_tag_id(tag_name: str | None) -> int | None:
    if not tag_name:
        return None
    if tag_name in _TAG_ID_CACHE:
        return _TAG_ID_CACHE[tag_name]

    resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/tags/", params={"name__iexact": tag_name})
    resp.raise_for_status()
    results = _json_dict(resp, f"tag lookup for {tag_name!r}").get("results")
    if not isinstance(results, list):
        raise UnexpectedResponseError(f"tag lookup for {tag_name!r}: 'results' is not a list")
    tag_id: object
    if results:
        tag_id = _pick_tag_id(tag_name, results)
    elif Config.PAPERLESS_DRY_RUN:
        if tag_name not in _DRY_RUN_TAGS_LOGGED:
            _DRY_RUN_TAGS_LOGGED.add(tag_name)
            logger.info("DRY RUN: tag %r doesn't exist; would create it", tag_name)
        return None
    else:
        # An explicit null owner: otherwise paperless makes the token's user the
        # owner and the tag can show as hidden to everyone else.
        create_resp = SESSION.post(
            f"{Config.PAPERLESS_BASE_URL}/api/tags/", json={"name": tag_name, "owner": None}
        )
        create_resp.raise_for_status()
        tag_id = _json_dict(create_resp, f"creating tag {tag_name!r}").get("id")
        if _is_id(tag_id):
            logger.info("Created new tag: %s (ID: %s)", tag_name, tag_id)
    if not isinstance(tag_id, int) or isinstance(tag_id, bool):
        raise UnexpectedResponseError(f"tag {tag_name!r}: response has no usable 'id'")

    _TAG_ID_CACHE[tag_name] = tag_id
    return tag_id


_DRY_RUN_TAGS_LOGGED: set[str] = set()

_DUPLICATE_TAGS_WARNED: set[tuple[str, str]] = set()


def _pick_tag_id(tag_name: str, results: list) -> object:
    """Choose one tag from a ``name__iexact`` lookup, the same one every run.

    Prefers exact spellings. Several exact matches happen when a user sees a
    shared tag and a private copy with the same name (paperless names are
    unique per owner). Taking whichever the API listed first could resolve
    the tag to a different ID on a later run, so a claim added under one ID
    would never be removed under the other. The lowest ID (normally the
    original, shared tag) is used, and the duplicate is reported once.
    """
    tags = [t for t in results if isinstance(t, dict) and _is_id(t.get("id"))]
    if not tags:
        return None
    exact = [t for t in tags if t.get("name") == tag_name] or tags
    chosen = min(exact, key=lambda t: t["id"])
    if len(exact) > 1:
        who = accounts.CURRENT_USER.label if accounts.CURRENT_USER else "default"
        if (who, tag_name) not in _DUPLICATE_TAGS_WARNED:
            _DUPLICATE_TAGS_WARNED.add((who, tag_name))
            logger.warning(
                "Tag %r exists %d times for this token (IDs %s); using ID %s. Delete or rename the "
                "extra copies so every user shares one tag.",
                tag_name,
                len(exact),
                ", ".join(str(t["id"]) for t in sorted(exact, key=lambda t: t["id"])),
                chosen["id"],
            )
    return chosen["id"]


class DocumentGoneError(Exception):
    """The document was deleted in paperless while the worker was handling it."""


def _is_api_error(resp: requests.Response) -> bool:
    """True if an error response was written by paperless' API, not by a proxy.

    paperless answers {"detail": ...}. Traefik, nginx and others send their
    own 404 page while paperless restarts, and taking that for "document
    deleted" threw away finished OCR.
    """
    try:
        data = resp.json()
    except ValueError:
        return False
    return isinstance(data, dict) and "detail" in data


def _raise_not_found(resp: requests.Response, doc_id: int) -> NoReturn:
    """Raise for a 404 about a document: gone, or only a proxy's answer."""
    if _is_api_error(resp):
        raise DocumentGoneError(doc_id)
    raise UnexpectedResponseError(
        f"document {doc_id}: HTTP 404 that didn't come from paperless (a proxy in front of it?)"
    )


def _fetch_document_fields(doc_id: int, fields: str) -> dict:
    """GET one document limited to ``fields``; DocumentGoneError on 404."""
    resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/", params={"fields": fields})
    if resp.status_code == 404:
        _raise_not_found(resp, doc_id)
    resp.raise_for_status()
    _check_paperless_version(resp)
    return _json_dict(resp, f"document {doc_id}")


def fetch_document_tags(doc_id: int) -> list[int]:
    """Return a document's current tag IDs, read fresh from paperless.

    The candidate list is fetched once at the start of a run, and a run can
    last hours (one large PDF ahead in the queue), so the tags in that list
    can be long out of date by the time a document is claimed or finished.
    Every tag write re-reads them first; see ``update_document``.
    Raises DocumentGoneError if the document no longer exists, and
    UnexpectedResponseError if the tags can't be read reliably.
    """
    return parse_tag_ids_strict(_fetch_document_fields(doc_id, "id,tags"), f"document {doc_id}")


def maybe_applied(exc: requests.RequestException) -> bool:
    """True if paperless may have carried out a write that failed with ``exc``.

    No answer (a timeout) or a gateway's 5xx says nothing about what happened
    behind it, unlike a 4xx.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status is None or status >= 500


def tags_match(doc_id: int, add: list[str | None], remove: list[str | None]) -> bool:
    """True if the document already has the ``add`` tags and none of the ``remove`` ones."""
    try:
        tags = set(fetch_document_tags(doc_id))
        return _resolve_tag_names(add) <= tags and not _resolve_tag_names(remove) & tags
    except (requests.RequestException, DocumentGoneError):
        return False


def has_no_content(doc_id: int) -> bool:
    """True if paperless has no text for the document."""
    content = _fetch_document_fields(doc_id, "id,content").get("content", "?")
    return content is None or (isinstance(content, str) and not content.strip())


def fetch_document_file_info(doc_id: int) -> tuple[str, bool]:
    """Return (original MIME type, has an archived PDF) as paperless records them.

    Used to tell a document the worker genuinely can't OCR from a download
    that came back as something other than the document (a proxy error or
    login page). Raises DocumentGoneError / RequestException.
    """
    data = _fetch_document_fields(doc_id, "id,mime_type,archived_file_name")
    mime_type = data.get("mime_type")
    if not isinstance(mime_type, str) or not mime_type:
        raise UnexpectedResponseError(f"document {doc_id}: 'mime_type' is missing")
    return mime_type, bool(data.get("archived_file_name"))


def _check_download_size(doc_id: int, resp: requests.Response) -> None:
    """Raise UnexpectedResponseError if a download is shorter than the stored file.

    With a Content-Length or chunked encoding, urllib3 already fails a body
    that ends early. A response with neither ends whenever the connection
    closes, so a dropped one looks complete, and PDFium may repair the short
    PDF into one with missing pages. Only then is the size paperless has on
    record compared (its metadata call is slow, so it isn't made every time).
    If that size can't be read, the download is used, with a warning.
    """
    if "Content-Length" in resp.headers or "Transfer-Encoding" in resp.headers:
        return
    try:
        meta_resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/metadata/")
        meta_resp.raise_for_status()
        meta = _json_dict(meta_resp, f"metadata of document {doc_id}")
    except requests.RequestException as exc:
        logger.warning("[DOC:%s] Couldn't check that the download is complete: %s", doc_id, exc)
        return
    archived = bool(meta.get("has_archive_version")) and not Config.PAPERLESS_DOWNLOAD_ORIGINAL
    expected = meta.get("archive_size" if archived else "original_size")
    if _is_id(expected) and expected != len(resp.content):
        raise UnexpectedResponseError(
            f"document {doc_id}: downloaded {len(resp.content):,} bytes, but paperless stores {expected:,}"
        )


def _resolve_tag_names(names: list[str | None]) -> set[int]:
    """Tag IDs for the configured (non-empty) tag names."""
    return {tag_id for name in names if (tag_id := get_or_create_tag_id(name))}


# Set when paperless has no bulk_edit endpoint, or only queues what it is sent;
# tag changes then PATCH the whole list.
_BULK_EDIT_UNAVAILABLE = False
# First paperless release whose bulk_edit answers before the change is made.
_BULK_EDIT_QUEUED_SINCE = (3, 5)
# How long to wait for a tag change that turned out to be queued.
QUEUED_TAGS_TIMEOUT = 120.0


def _stop_using_bulk_edit(why: str) -> None:
    """PATCH the whole tag list from now on.

    A queued change is no use here: it runs whenever paperless' task queue
    gets to it (after a long import, say), so the worker would act on tags
    that aren't there yet, and a late claim could land on a finished document.
    """
    global _BULK_EDIT_UNAVAILABLE
    if not _BULK_EDIT_UNAVAILABLE:
        _BULK_EDIT_UNAVAILABLE = True
        logger.info("%s; changing tags by PATCHing the whole list instead", why)


def _check_paperless_version(resp: requests.Response) -> None:
    """Leave bulk_edit alone if the X-Version header names a release that queues it."""
    found = re.match(r"v?(\d+)\.(\d+)", str(resp.headers.get("X-Version", "")))
    if found and Config.PAPERLESS_ATOMIC_TAGS and (int(found[1]), int(found[2])) >= _BULK_EDIT_QUEUED_SINCE:
        _stop_using_bulk_edit(f"paperless {found[0]} queues bulk tag changes")


def _wait_for_queued_tags(doc_id: int, added: set[int], removed: set[int]) -> None:
    """Wait until a queued tag change shows on the document, or raise."""
    deadline = time.monotonic() + QUEUED_TAGS_TIMEOUT
    while True:
        tags = set(fetch_document_tags(doc_id))
        if added <= tags and not removed & tags:
            return
        if time.monotonic() >= deadline or SHUTDOWN.is_set():
            raise UnexpectedResponseError(
                f"document {doc_id}: paperless queued the tag change but hasn't made it"
            )
        time.sleep(0.5)


def _patch_document(url: str, doc_id: int, body: Mapping[str, object]) -> requests.Response:
    """PATCH a document and require paperless' own answer to a success.

    It returns the document. Anything else with a 2xx (a login page) means
    nothing was stored, and the caller is about to delete its only copy of
    the OCR text. Error responses are returned for the caller to handle.
    """
    resp = SESSION.patch(url, json=body)
    if resp.ok and _json_dict(resp, f"updating document {doc_id}").get("id") != doc_id:
        raise UnexpectedResponseError(f"updating document {doc_id}: the answer isn't that document")
    return resp


def _write_document(
    doc_id: int, current: set[int], add_ids: set[int], remove_ids: set[int], content: str | None
) -> requests.Response:
    """Send one update: content (if any), then the tag changes.

    Atomic mode (PAPERLESS_ATOMIC_TAGS) PATCHes only ``content`` and changes
    tags with bulk_edit ``modify_tags``, which adds and removes single tags
    on the server instead of replacing the list, so a tag someone sets in
    paperless between the worker's read and write is kept. Content goes
    first: if the tag step then fails, the document is still queued and the
    retry rewrites the same (cached) text, whereas tags first could mark it
    done without its text. paperless runs "Document Updated" workflows for
    both requests, so notification workflows filtered on the done tag still
    fire.
    """
    global _BULK_EDIT_UNAVAILABLE
    url = f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/"
    if not Config.PAPERLESS_ATOMIC_TAGS or _BULK_EDIT_UNAVAILABLE:
        body: dict[str, str | list[int]] = {"tags": sorted((current - remove_ids) | add_ids)}
        if content is not None:
            body["content"] = content
        return _patch_document(url, doc_id, body)

    resp: requests.Response | None = None
    if content is not None:
        resp = _patch_document(url, doc_id, {"content": content})
        if not resp.ok:
            return resp
    to_add = sorted(add_ids - current)
    to_remove = sorted((remove_ids - add_ids) & current)
    if not to_add and not to_remove:
        assert resp is not None  # update_document returns early when nothing changes
        return resp
    bulk = SESSION.post(
        f"{Config.PAPERLESS_BASE_URL}/api/documents/bulk_edit/",
        json={
            "documents": [doc_id],
            "method": "modify_tags",
            "parameters": {"add_tags": to_add, "remove_tags": to_remove},
        },
    )
    if bulk.status_code in (404, 405) and not _is_api_error(bulk):
        # Not remembered: a proxy's error page says nothing about paperless.
        raise UnexpectedResponseError(f"bulk_edit: HTTP {bulk.status_code} that didn't come from paperless")
    if bulk.status_code in (404, 405):
        _BULK_EDIT_UNAVAILABLE = True
        logger.warning(
            "paperless has no usable bulk_edit endpoint (HTTP %s); changing tags by PATCHing the whole "
            "list instead (set PAPERLESS_ATOMIC_TAGS=false to silence this)",
            bulk.status_code,
        )
        return _patch_document(url, doc_id, {"tags": sorted((current - remove_ids) | add_ids)})
    if bulk.status_code == 400:
        # bulk_edit answers 400, not 404, for a document that no longer exists.
        fetch_document_tags(doc_id)  # raises DocumentGoneError if it's gone
    if bulk.ok:
        answer = _json_dict(bulk, "bulk_edit")
        if answer.get("result") != "OK":
            raise UnexpectedResponseError(f"document {doc_id}: bulk_edit didn't confirm the tag change")
        if answer.get("task_id"):  # accepted, not done
            _stop_using_bulk_edit("paperless queues bulk tag changes")
            _wait_for_queued_tags(doc_id, set(to_add), set(to_remove))
    return bulk


def update_document(
    doc_id: int,
    add: list[str | None] | None = None,
    remove: list[str | None] | None = None,
    content: str | None = None,
) -> list[int]:
    """Add/remove the named tags on a document, optionally replacing its content.

    The document's tags are re-read first and only the named tags change,
    so tags someone added or removed in paperless while the worker was busy
    are kept (see _write_document for how the write itself avoids losing a
    concurrent edit). ``None`` names (unset optional tags) are ignored; a
    tag in both lists ends up added. Nothing is sent when the tags wouldn't
    change and there's no content.

    Tags are passed by name so a 400 caused by a tag that was deleted (and
    perhaps recreated) in paperless since its ID was cached can be retried
    once with freshly resolved IDs. Returns the document's tag IDs as the
    worker expects them after the write. Raises DocumentGoneError if the
    document was deleted, and requests.RequestException for any other failure.
    """
    add, remove = add or [], remove or []
    for attempt in (1, 2):
        add_ids, remove_ids = _resolve_tag_names(add), _resolve_tag_names(remove)
        current = set(fetch_document_tags(doc_id))
        new_tags = (current - remove_ids) | add_ids
        if new_tags == current and content is None:
            return sorted(current)

        resp = _write_document(doc_id, current, add_ids, remove_ids, content)
        if resp.status_code == 404:
            _raise_not_found(resp, doc_id)
        if resp.status_code == 400 and attempt == 1:
            _TAG_ID_CACHE.clear()
            if (_resolve_tag_names(add), _resolve_tag_names(remove)) != (add_ids, remove_ids):
                logger.warning("[DOC:%s] Tag IDs changed in paperless; retrying the update once", doc_id)
                continue
        resp.raise_for_status()
        return sorted(new_tags)
    raise AssertionError("unreachable")  # pragma: no cover - the loop always returns or raises


def wait_for_paperless() -> None:
    """Block until GET /api/ answers 200, or fail.

    401/403 means paperless is up but rejected the token, which waiting
    won't fix, so that fails at once with the real cause instead of being
    reported as "did not become ready" after the full timeout.
    """
    logger.info("Waiting for Paperless API at %s ...", Config.PAPERLESS_BASE_URL)
    deadline = time.monotonic() + Config.PAPERLESS_STARTUP_TIMEOUT
    last = "no answer yet"
    while time.monotonic() < deadline:
        try:
            resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/", timeout=5)
            if resp.status_code == 200:
                logger.info("Paperless API is ready.")
                return
            if resp.status_code in (401, 403):
                who = (
                    f"the token for user {accounts.CURRENT_USER.name!r}"
                    if accounts.CURRENT_USER and accounts.CURRENT_USER.name
                    else "PAPERLESS_API_TOKEN"
                )
                raise PaperlessAuthError(
                    f"Paperless rejected {who} (HTTP {resp.status_code}). "
                    "Check the token (paperless: Settings -> My Profile -> API Token)."
                )
            last = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
        runtime._interruptible_sleep(2)
    raise RuntimeError(
        f"Paperless API did not become ready within {Config.PAPERLESS_STARTUP_TIMEOUT}s (last: {last})"
    )


def _paginate_documents(params: dict) -> list[dict]:
    """GET /api/documents/ with ``params`` and follow pagination to the end.

    Ordered by ID: paperless' default ordering isn't unique, so page
    boundaries could shift between requests and a document fall between two
    pages. Duplicates are dropped for the same reason.
    """
    params = {"ordering": "id", **params}
    docs: list[dict] = []
    seen: set[object] = set()
    page = 1
    while True:
        params["page"] = page
        resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/", params=params)
        if resp.status_code == 404 and page > 1 and _is_api_error(resp):
            break  # documents left the list since the last page, so this one no longer exists
        resp.raise_for_status()
        data = _json_dict(resp, "document list")
        results = data.get("results")
        if not isinstance(results, list):
            raise UnexpectedResponseError("document list: 'results' is not a list")
        added = 0
        for doc in results:
            if not isinstance(doc, dict) or doc.get("id") in seen:
                continue
            seen.add(doc.get("id"))
            docs.append(doc)
            added += 1
        runtime.HEARTBEAT.beat()
        if not data.get("next"):
            break
        if not added:
            # A proxy that drops the query string (or a broken paperless)
            # serves the same page forever; this loop would never end.
            raise UnexpectedResponseError(
                f"document list: page {page} added no new documents but says there are more"
            )
        page += 1
    return docs


def already_done(tag_ids: list[int]) -> bool:
    """True if the processed tag keeps a document out of the regular queue.

    The error and partial tags cancel that when there is an input tag: the
    log and the docs say to re-apply it to retry such a document, but the
    processed tag (from an earlier success, or the partial one itself) kept
    it queued forever without a word. In "process all" mode nothing asks for
    a retry, so there the processed tag always counts.
    """
    if get_or_create_tag_id(Config.PAPERLESS_PROCESSED_TAG) not in tag_ids:
        return False
    retry = _resolve_tag_names([Config.PAPERLESS_ERROR_TAG, Config.PAPERLESS_PARTIAL_TAG])
    return not Config.PAPERLESS_INPUT_TAG or not retry & set(tag_ids)


_DONE_WARNED: set[tuple[str, int]] = set()


def _drop_done(docs: list[dict]) -> list[dict]:
    """Remove finished documents that still have the input tag, and say so once for each."""
    who = accounts.CURRENT_USER.label if accounts.CURRENT_USER else "default"
    ai_tag_ids = resolve_ai_tag_ids()  # those are redone whatever other tags they have
    done = {
        d["id"]
        for d in docs
        if already_done(tag_ids := get_tag_ids_from_doc(d)) and not ai_tag_ids & set(tag_ids)
    }
    runtime.RUN_STATS.already_done |= done
    if new := {i for i in done if (who, i) not in _DONE_WARNED}:
        _DONE_WARNED.update((who, i) for i in new)
        logger.warning(
            "%d document(s) have %r but were OCR'd before (%r), so they stay as they are: %s. "
            "To OCR one again, remove %r from it.",
            len(new),
            Config.PAPERLESS_INPUT_TAG,
            Config.PAPERLESS_PROCESSED_TAG,
            ", ".join(map(str, sorted(new)[:20])) + (", ..." if len(new) > 20 else ""),
            Config.PAPERLESS_PROCESSED_TAG,
        )
    return [d for d in docs if d.get("id") not in done]


# user_can_change (paperless 2.x+) spares downloading a document that can't be updated.
_LIST_FIELDS = "id,title,tags,user_can_change"


def fetch_candidate_documents() -> list[dict]:
    params: dict = {"page_size": 100, "fields": _LIST_FIELDS}

    input_tag_id = None
    if Config.PAPERLESS_INPUT_TAG:
        input_tag_id = get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
        if not input_tag_id:
            # Only in a dry run, which doesn't create it. Without this return
            # the unfiltered query below would list every document.
            logger.warning("Input tag '%s' doesn't exist, so no document has it.", Config.PAPERLESS_INPUT_TAG)
            return []
        params["tags__id"] = input_tag_id

    processing_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    excluded_tag_ids = [processing_tag_id] if processing_tag_id else []
    # With an input tag, finished documents are sorted out by _drop_done()
    # below, and re-applying it to a skipped or failed one is a request.
    if not Config.PAPERLESS_REPROCESS and not Config.PAPERLESS_INPUT_TAG:
        tracking_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSED_TAG)
        if tracking_tag_id:
            excluded_tag_ids.insert(0, tracking_tag_id)
        if Config.PAPERLESS_USE_EMBEDDED_TEXT:
            skipped_tag_id = get_or_create_tag_id(Config.PAPERLESS_SKIPPED_TAG)
            if skipped_tag_id:
                excluded_tag_ids.append(skipped_tag_id)
        # Without one, a document that fails every time would be OCR'd again
        # on every poll; removing the error tag retries it.
        error_tag_id = get_or_create_tag_id(Config.PAPERLESS_ERROR_TAG)
        if error_tag_id:
            excluded_tag_ids.append(error_tag_id)
    if excluded_tag_ids:
        params["tags__id__none"] = ",".join(map(str, excluded_tag_ids))

    docs = _paginate_documents(params)

    # Paperless' tag filter can be permissive depending on version; double
    # check membership explicitly when an input tag was requested.
    if input_tag_id:
        docs = [d for d in docs if input_tag_id in get_tag_ids_from_doc(d)]
        if not Config.PAPERLESS_REPROCESS:
            docs = _drop_done(docs)

    # The AI tag is an explicit request for the vision LLM, so unlike the
    # regular input tag it also picks up documents already marked processed
    # (e.g. one PaddleOCR read badly); the tag is removed once it's done.
    ai_tag_ids = sorted(resolve_ai_tag_ids())
    if ai_tag_ids:
        listed = {d.get("id") for d in docs}
        ai_docs = []
        for ai_tag_id in ai_tag_ids:
            ai_params: dict = {"page_size": 100, "fields": _LIST_FIELDS, "tags__id": ai_tag_id}
            if processing_tag_id:
                ai_params["tags__id__none"] = str(processing_tag_id)
            for d in _paginate_documents(ai_params):
                # A document with two AI tags is listed under both; keep it once.
                if ai_tag_id in get_tag_ids_from_doc(d) and d.get("id") not in listed:
                    listed.add(d.get("id"))
                    ai_docs.append(d)
        docs = sorted(docs + ai_docs, key=lambda d: d.get("id") or 0)

    return docs
