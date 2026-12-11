"""Multi-user mode: per-user paperless tokens and LLM keys."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import ocr_worker

ENV = {
    "PAPERLESS_USERS": "alice, Bob",
    "PAPERLESS_API_TOKEN_ALICE": "tok-a",
    "PAPERLESS_API_TOKEN_BOB": "tok-b",
    "AI_OCR_API_KEY_BOB": "key-b",
}


def test_single_token_setup_is_unchanged():
    users, errors = ocr_worker.build_users({"PAPERLESS_API_TOKEN": "t"})
    assert errors == []
    assert [(u.name, u.token, u.ai_key) for u in users] == [("", "t", None)]


def test_no_token_and_no_users_yields_nothing_for_main_to_report():
    assert ocr_worker.build_users({}) == ([], [])


def test_users_are_parsed_with_optional_own_ai_key():
    users, errors = ocr_worker.build_users(ENV)
    assert errors == []
    assert [(u.name, u.token, u.ai_key) for u in users] == [
        ("alice", "tok-a", None),
        ("Bob", "tok-b", "key-b"),
    ]
    assert users[0].health is not users[1].health


@pytest.mark.parametrize(
    ("env", "needle"),
    [
        ({**ENV, "PAPERLESS_API_TOKEN": "x"}, "not both"),
        ({"PAPERLESS_USERS": "alice"}, "PAPERLESS_API_TOKEN_ALICE is required"),
        ({**ENV, "PAPERLESS_USERS": "alice,ALICE"}, "more than once"),
        ({**ENV, "PAPERLESS_USERS": "al ice,bob"}, "letters, digits"),
        ({**ENV, "PAPERLESS_API_TOKEN_CAROL": "c"}, "isn't in PAPERLESS_USERS"),
        ({**ENV, "AI_OCR_API_KEY_CAROL": "c"}, "isn't in PAPERLESS_USERS"),
        ({"PAPERLESS_USERS": " , ", "PAPERLESS_API_TOKEN": ""}, "lists no users"),
        ({"PAPERLESS_API_TOKEN_ALICE": "a", "PAPERLESS_API_TOKEN": "t"}, "PAPERLESS_USERS isn't"),
    ],
)
def test_bad_user_config_is_reported(env, needle):
    _, errors = ocr_worker.build_users(env)
    assert any(needle in e for e in errors), errors


@pytest.fixture(autouse=True)
def _restore_user_state(monkeypatch):
    """use_user() rebinds module globals and the session token; undo it after each test."""
    monkeypatch.setitem(
        ocr_worker.SESSION.headers, "Authorization", ocr_worker.SESSION.headers["Authorization"]
    )
    monkeypatch.setattr(ocr_worker, "AI_HEALTH", ocr_worker.AI_HEALTH)
    monkeypatch.setattr(ocr_worker, "_AI_CLIENT", None)
    monkeypatch.setattr(ocr_worker, "CURRENT_USER", None)
    monkeypatch.setattr(ocr_worker, "USERS", [])
    ocr_worker._TAG_ID_CACHE.clear()
    yield
    ocr_worker.LOG_USER.set("")


@pytest.fixture
def two_users(monkeypatch):
    users, _ = ocr_worker.build_users(ENV)
    monkeypatch.setattr(ocr_worker, "USERS", users)
    monkeypatch.setattr(ocr_worker, "CURRENT_USER", None)
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_API_KEY", "shared")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_PROVIDER", "openai-compatible")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_BASE_URL", "http://llm/v1")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_MODEL", "m")
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_DELAY_SECONDS", 0)
    return users


def test_use_user_switches_token_key_and_caches(two_users):
    alice, bob = two_users
    ocr_worker._TAG_ID_CACHE["x"] = 1
    ocr_worker._AI_CLIENT = object()

    ocr_worker.use_user(bob)
    assert ocr_worker.SESSION.headers["Authorization"] == "Token tok-b"
    assert ocr_worker.ai_settings().api_key == "key-b"
    assert ocr_worker.AI_HEALTH is bob.health
    assert ocr_worker._TAG_ID_CACHE == {} and ocr_worker._AI_CLIENT is None

    ocr_worker.use_user(alice)
    assert ocr_worker.SESSION.headers["Authorization"] == "Token tok-a"
    assert ocr_worker.ai_settings().api_key == "shared"  # falls back to the shared key
    assert ocr_worker.AI_HEALTH is alice.health


def test_llm_client_never_receives_a_paperless_token(two_users):
    ocr_worker.use_user(two_users[1])
    client = ocr_worker.get_ai_client()
    assert "tok-b" not in str(client._session.headers)
    assert client._session is not ocr_worker.SESSION


def test_each_user_runs_with_their_own_token(monkeypatch, two_users):
    seen = []
    monkeypatch.setattr(
        ocr_worker, "run_once", lambda: seen.append(ocr_worker.SESSION.headers["Authorization"])
    )
    ocr_worker.run_users()
    assert seen == ["Token tok-a", "Token tok-b"]


def test_one_users_failure_does_not_starve_the_others(monkeypatch, two_users):
    seen = []

    def run():
        seen.append(ocr_worker.CURRENT_USER.name)
        if ocr_worker.CURRENT_USER.name == "alice":
            raise RuntimeError("401")

    monkeypatch.setattr(ocr_worker, "run_once", run)
    with pytest.raises(RuntimeError, match="user\\(s\\): alice"):
        ocr_worker.run_users()
    assert seen == ["alice", "Bob"]


def test_engine_failure_stops_everyone(monkeypatch, two_users):
    seen = []

    def run():
        seen.append(1)
        raise ocr_worker.OCREngineUnavailableError("no engine")

    monkeypatch.setattr(ocr_worker, "run_once", run)
    with pytest.raises(ocr_worker.OCREngineUnavailableError):
        ocr_worker.run_users()
    assert seen == [1]


def test_one_users_ai_outage_does_not_hold_the_others(two_users):
    alice, bob = two_users
    ocr_worker.use_user(alice)
    ocr_worker.AI_HEALTH.mark_down()
    ocr_worker.use_user(bob)
    assert not ocr_worker.AI_HEALTH.down
    ocr_worker.use_user(alice)
    assert ocr_worker.AI_HEALTH.down


def test_single_user_run_uses_that_users_token(monkeypatch):
    seen = []
    monkeypatch.setattr(
        ocr_worker, "run_once", lambda: seen.append(ocr_worker.SESSION.headers["Authorization"])
    )
    ocr_worker.run_users([ocr_worker.PaperlessUser("", "solo")])
    assert seen == ["Token solo"]


def test_each_users_effective_ai_key_is_validated(monkeypatch, two_users):
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_PROVIDER", "openai")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_BASE_URL", "")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_MODEL", "gpt-4o")
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_API_KEY", None)  # alice has no key at all
    assert any("key" in e.lower() for e in ocr_worker.validate_ai_config())
    two_users[0].ai_key = "own"
    assert ocr_worker.validate_ai_config() == []


def test_probe_runs_once_per_user_with_their_key(monkeypatch, two_users):
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_STARTUP_CHECK", True)
    calls = []
    monkeypatch.setattr(
        ocr_worker,
        "probe_ai_backend",
        lambda client, health, label: calls.append((client.settings.api_key, label)),
    )
    for thread in ocr_worker.start_ai_probe(two_users):
        thread.join(2)
    assert sorted(calls) == [("key-b", "Bob"), ("shared", "alice")]


def test_invisible_tags_are_reported(monkeypatch, two_users):
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_INPUT_TAG", "to_ocr")

    def get(url, params=None, **_):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"results": [] if params["name__iexact"] == "to_ocr" else [{"id": 1}]}
        return resp

    monkeypatch.setattr(ocr_worker.SESSION, "get", get)
    assert ocr_worker.warn_invisible_tags(two_users[0]) == ["to_ocr"]


def test_outage_note_names_the_user(monkeypatch, two_users):
    ocr_worker.use_user(two_users[1])
    post = MagicMock()
    monkeypatch.setattr(ocr_worker.SESSION, "post", post)
    ocr_worker.AI_HEALTH.mark_down()
    ocr_worker.notify_ai_down(5)
    assert "user Bob" in post.call_args.kwargs["json"]["note"]


def test_log_lines_carry_the_user_name_in_multi_user_mode(two_users, caplog):
    import logging

    caplog.set_level(logging.INFO, logger=ocr_worker.logger.name)
    ocr_worker.use_user(two_users[1])
    ocr_worker.logger.info("[DOC:%s] Starting processing: %s", 7, "x")
    assert caplog.records[-1].getMessage() == "[Bob] [DOC:7] Starting processing: x"
    ocr_worker.use_user(two_users[0])
    ocr_worker.logger.info("hello")
    assert caplog.records[-1].getMessage() == "[alice] hello"


def test_single_user_logs_have_no_prefix(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=ocr_worker.logger.name)
    ocr_worker.use_user(ocr_worker.PaperlessUser("", "t"))
    ocr_worker.logger.info("plain")
    assert caplog.records[-1].getMessage() == "plain"


def test_other_threads_are_not_labelled(two_users, caplog):
    import logging
    import threading

    caplog.set_level(logging.INFO, logger=ocr_worker.logger.name)
    ocr_worker.use_user(two_users[0])
    t = threading.Thread(target=lambda: ocr_worker.logger.info("from thread"))
    t.start()
    t.join()
    assert caplog.records[-1].getMessage() == "from thread"


def test_users_sharing_a_key_get_one_startup_probe(monkeypatch, two_users):
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_STARTUP_CHECK", True)
    two_users[1].ai_key = None  # both on the shared key now
    calls = []
    monkeypatch.setattr(
        ocr_worker,
        "probe_ai_backend",
        lambda client, health, label: calls.append((client.settings.api_key, label, health)),
    )
    for thread in ocr_worker.start_ai_probe(two_users):
        thread.join(2)
    assert len(calls) == 1
    key, label, health = calls[0]
    assert (key, label) == ("shared", "alice, Bob")
    health.mark_down()
    assert two_users[0].health.down and two_users[1].health.down
    health.mark_up()
    assert not two_users[0].health.down and not two_users[1].health.down


def test_each_user_has_their_own_outage_marker(two_users):
    markers = {u.health.marker for u in two_users}
    assert len(markers) == 2 and ocr_worker.AI_HEALTH.marker not in markers


def test_one_rejected_token_at_startup_does_not_stop_the_others(monkeypatch, two_users, caplog):
    def wait():
        if ocr_worker.CURRENT_USER.name == "alice":
            raise ocr_worker.PaperlessAuthError("Paperless rejected the token for user 'alice' (HTTP 401).")

    created, warned = [], []
    monkeypatch.setattr(ocr_worker, "wait_for_paperless", wait)
    monkeypatch.setattr(
        ocr_worker, "ensure_model_tags_exist", lambda: created.append(ocr_worker.CURRENT_USER.name)
    )
    monkeypatch.setattr(ocr_worker, "warn_invisible_tags", lambda user: warned.append(user.name))
    ocr_worker.connect_users(two_users)
    assert created == ["Bob"] and warned == []  # tags set up by the first accepted user
    assert "User alice is skipped" in caplog.text


def test_every_token_rejected_still_fails_startup(monkeypatch, two_users):
    def wait():
        raise ocr_worker.PaperlessAuthError("rejected")

    monkeypatch.setattr(ocr_worker, "wait_for_paperless", wait)
    with pytest.raises(ocr_worker.PaperlessAuthError, match="every user"):
        ocr_worker.connect_users(two_users)


def test_single_user_rejected_token_still_fails_fast(monkeypatch):
    def wait():
        raise ocr_worker.PaperlessAuthError("rejected")

    monkeypatch.setattr(ocr_worker, "wait_for_paperless", wait)
    with pytest.raises(ocr_worker.PaperlessAuthError, match="rejected"):
        ocr_worker.connect_users([ocr_worker.PaperlessUser("", "t")])


def test_startup_tag_errors_do_not_stop_the_worker(monkeypatch, two_users):
    import requests

    monkeypatch.setattr(ocr_worker, "wait_for_paperless", lambda: None)

    def boom():
        raise requests.HTTPError("500")

    monkeypatch.setattr(ocr_worker, "ensure_model_tags_exist", boom)
    monkeypatch.setattr(ocr_worker, "warn_invisible_tags", lambda user: [])
    ocr_worker.connect_users(two_users)  # must not raise


def test_tag_visibility_check_survives_http_errors(monkeypatch, two_users):
    import requests

    monkeypatch.setattr(ocr_worker.SESSION, "get", MagicMock(side_effect=requests.ConnectionError("x")))
    assert ocr_worker.warn_invisible_tags(two_users[0]) == []


def test_per_user_ai_key_without_ai_is_a_config_error(monkeypatch, two_users):
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_BASE_URL", "")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_MODEL", "")
    monkeypatch.setattr(ocr_worker.Config, "AI_OCR_API_KEY", None)
    errors = ocr_worker.validate_ai_config()
    assert any("AI_OCR_API_KEY_BOB" in e for e in errors), errors


def _tag_lookup(monkeypatch, results):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"results": results}
    monkeypatch.setattr(ocr_worker.SESSION, "get", MagicMock(return_value=resp))


def test_duplicate_tag_names_resolve_to_the_same_id_every_time(monkeypatch, two_users, caplog):
    ocr_worker._DUPLICATE_TAGS_WARNED.clear()
    ocr_worker.use_user(two_users[1])
    _tag_lookup(monkeypatch, [{"id": 40, "name": "to_ocr"}, {"id": 7, "name": "to_ocr"}])
    assert ocr_worker.get_or_create_tag_id("to_ocr") == 7
    ocr_worker._TAG_ID_CACHE.clear()
    _tag_lookup(monkeypatch, [{"id": 7, "name": "to_ocr"}, {"id": 40, "name": "to_ocr"}])
    assert ocr_worker.get_or_create_tag_id("to_ocr") == 7
    assert caplog.text.count("exists 2 times") == 1  # warned once, not every run


def test_exact_spelling_still_wins_over_lower_id(monkeypatch):
    _tag_lookup(monkeypatch, [{"id": 1, "name": "To_OCR"}, {"id": 9, "name": "to_ocr"}])
    ocr_worker._TAG_ID_CACHE.clear()
    assert ocr_worker.get_or_create_tag_id("to_ocr") == 9
