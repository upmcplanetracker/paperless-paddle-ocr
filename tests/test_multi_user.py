"""Multi-user mode: per-user paperless tokens and LLM keys."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from worker import accounts, configuration, paperless_api, pipeline, runtime, startup, vision

ENV = {
    "PAPERLESS_USERS": "alice, Bob",
    "PAPERLESS_API_TOKEN_ALICE": "tok-a",
    "PAPERLESS_API_TOKEN_BOB": "tok-b",
    "AI_OCR_API_KEY_BOB": "key-b",
}


def test_single_token_setup_is_unchanged():
    users, errors = accounts.build_users({"PAPERLESS_API_TOKEN": "t"})
    assert errors == []
    assert [(u.name, u.token, u.ai_key) for u in users] == [("", "t", None)]


def test_no_token_and_no_users_yields_nothing_for_main_to_report():
    assert accounts.build_users({}) == ([], [])


def test_users_are_parsed_with_optional_own_ai_key():
    users, errors = accounts.build_users(ENV)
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
    _, errors = accounts.build_users(env)
    assert any(needle in e for e in errors), errors


@pytest.fixture(autouse=True)
def _restore_user_state(monkeypatch):
    """use_user() rebinds module globals and the session token; undo it after each test."""
    monkeypatch.setitem(
        paperless_api.SESSION.headers, "Authorization", paperless_api.SESSION.headers["Authorization"]
    )
    monkeypatch.setattr(accounts, "AI_HEALTH", accounts.AI_HEALTH)
    monkeypatch.setattr(vision, "_AI_CLIENT", None)
    monkeypatch.setattr(accounts, "CURRENT_USER", None)
    monkeypatch.setattr(accounts, "USERS", [])
    paperless_api._TAG_ID_CACHE.clear()
    yield
    runtime.LOG_USER.set("")


@pytest.fixture
def two_users(monkeypatch):
    users, _ = accounts.build_users(ENV)
    monkeypatch.setattr(accounts, "USERS", users)
    monkeypatch.setattr(accounts, "CURRENT_USER", None)
    monkeypatch.setattr(configuration.Config, "AI_OCR_API_KEY", "shared")
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "openai-compatible")
    monkeypatch.setattr(configuration.Config, "AI_OCR_BASE_URL", "http://llm/v1")
    monkeypatch.setattr(configuration.Config, "AI_OCR_MODEL", "m")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    return users


def test_use_user_switches_token_key_and_caches(two_users):
    alice, bob = two_users
    paperless_api._TAG_ID_CACHE["x"] = 1
    vision._AI_CLIENT = object()

    vision.use_user(bob)
    assert paperless_api.SESSION.headers["Authorization"] == "Token tok-b"
    assert vision.ai_settings().api_key == "key-b"
    assert accounts.AI_HEALTH is bob.health
    assert paperless_api._TAG_ID_CACHE == {} and vision._AI_CLIENT is None

    vision.use_user(alice)
    assert paperless_api.SESSION.headers["Authorization"] == "Token tok-a"
    assert vision.ai_settings().api_key == "shared"  # falls back to the shared key
    assert accounts.AI_HEALTH is alice.health


def test_llm_client_never_receives_a_paperless_token(two_users):
    vision.use_user(two_users[1])
    client = vision.get_ai_client()
    assert "tok-b" not in str(client._session.headers)
    assert client._session is not paperless_api.SESSION


def test_each_user_runs_with_their_own_token(monkeypatch, two_users):
    seen = []
    monkeypatch.setattr(
        pipeline, "run_once", lambda: seen.append(paperless_api.SESSION.headers["Authorization"])
    )
    pipeline.run_users()
    assert seen == ["Token tok-a", "Token tok-b"]


def test_one_users_failure_does_not_starve_the_others(monkeypatch, two_users):
    seen = []

    def run():
        seen.append(accounts.CURRENT_USER.name)
        if accounts.CURRENT_USER.name == "alice":
            raise RuntimeError("401")

    monkeypatch.setattr(pipeline, "run_once", run)
    with pytest.raises(RuntimeError, match="user\\(s\\): alice"):
        pipeline.run_users()
    assert seen == ["alice", "Bob"]


def test_engine_failure_stops_everyone(monkeypatch, two_users):
    seen = []

    def run():
        seen.append(1)
        raise runtime.OCREngineUnavailableError("no engine")

    monkeypatch.setattr(pipeline, "run_once", run)
    with pytest.raises(runtime.OCREngineUnavailableError):
        pipeline.run_users()
    assert seen == [1]


def test_one_users_ai_outage_does_not_hold_the_others(two_users):
    alice, bob = two_users
    vision.use_user(alice)
    accounts.AI_HEALTH.mark_down()
    vision.use_user(bob)
    assert not accounts.AI_HEALTH.down
    vision.use_user(alice)
    assert accounts.AI_HEALTH.down


def test_single_user_run_uses_that_users_token(monkeypatch):
    seen = []
    monkeypatch.setattr(
        pipeline, "run_once", lambda: seen.append(paperless_api.SESSION.headers["Authorization"])
    )
    pipeline.run_users([accounts.PaperlessUser("", "solo")])
    assert seen == ["Token solo"]


def test_each_users_effective_ai_key_is_validated(monkeypatch, two_users):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "openai")
    monkeypatch.setattr(configuration.Config, "AI_OCR_BASE_URL", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_MODEL", "gpt-4o")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(configuration.Config, "AI_OCR_API_KEY", None)  # alice has no key at all
    assert any("key" in e.lower() for e in startup.validate_ai_config())
    two_users[0].ai_key = "own"
    assert startup.validate_ai_config() == []


def test_probe_runs_once_per_user_with_their_key(monkeypatch, two_users):
    monkeypatch.setattr(configuration.Config, "AI_OCR_STARTUP_CHECK", True)
    calls = []
    monkeypatch.setattr(
        vision,
        "probe_ai_backend",
        lambda client, health, label: calls.append((client.settings.api_key, label)),
    )
    for thread in vision.start_ai_probe(two_users):
        thread.join(2)
    assert sorted(calls) == [("key-b", "Bob"), ("shared", "alice")]


def test_invisible_tags_are_reported(monkeypatch, two_users):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")

    def get(url, params=None, **_):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"results": [] if params["name__iexact"] == "to_ocr" else [{"id": 1}]}
        return resp

    monkeypatch.setattr(paperless_api.SESSION, "get", get)
    assert startup.warn_invisible_tags(two_users[0]) == ["to_ocr"]


def test_outage_note_names_the_user(monkeypatch, two_users):
    vision.use_user(two_users[1])
    post = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    accounts.AI_HEALTH.mark_down()
    vision.notify_ai_down(5)
    assert "user Bob" in post.call_args.kwargs["json"]["note"]


def test_log_lines_carry_the_user_name_in_multi_user_mode(two_users, caplog):
    import logging

    caplog.set_level(logging.INFO, logger=runtime.logger.name)
    vision.use_user(two_users[1])
    runtime.logger.info("[DOC:%s] Starting processing: %s", 7, "x")
    assert caplog.records[-1].getMessage() == "[Bob] [DOC:7] Starting processing: x"
    vision.use_user(two_users[0])
    runtime.logger.info("hello")
    assert caplog.records[-1].getMessage() == "[alice] hello"


def test_single_user_logs_have_no_prefix(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=runtime.logger.name)
    vision.use_user(accounts.PaperlessUser("", "t"))
    runtime.logger.info("plain")
    assert caplog.records[-1].getMessage() == "plain"


def test_other_threads_are_not_labelled(two_users, caplog):
    import logging
    import threading

    caplog.set_level(logging.INFO, logger=runtime.logger.name)
    vision.use_user(two_users[0])
    t = threading.Thread(target=lambda: runtime.logger.info("from thread"))
    t.start()
    t.join()
    assert caplog.records[-1].getMessage() == "from thread"


def test_users_sharing_a_key_get_one_startup_probe(monkeypatch, two_users):
    monkeypatch.setattr(configuration.Config, "AI_OCR_STARTUP_CHECK", True)
    two_users[1].ai_key = None  # both on the shared key now
    calls = []
    monkeypatch.setattr(
        vision,
        "probe_ai_backend",
        lambda client, health, label: calls.append((client.settings.api_key, label, health)),
    )
    for thread in vision.start_ai_probe(two_users):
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
    assert len(markers) == 2 and accounts.AI_HEALTH.marker not in markers


def test_one_rejected_token_at_startup_does_not_stop_the_others(monkeypatch, two_users, caplog):
    def wait():
        if accounts.CURRENT_USER.name == "alice":
            raise runtime.PaperlessAuthError("Paperless rejected the token for user 'alice' (HTTP 401).")

    created, warned = [], []
    monkeypatch.setattr(paperless_api, "wait_for_paperless", wait)
    monkeypatch.setattr(
        startup, "ensure_model_tags_exist", lambda: created.append(accounts.CURRENT_USER.name)
    )
    monkeypatch.setattr(startup, "warn_invisible_tags", lambda user: warned.append(user.name))
    startup.connect_users(two_users)
    assert created == ["Bob"] and warned == []  # tags set up by the first accepted user
    assert "User alice is skipped" in caplog.text


def test_every_token_rejected_still_fails_startup(monkeypatch, two_users):
    def wait():
        raise runtime.PaperlessAuthError("rejected")

    monkeypatch.setattr(paperless_api, "wait_for_paperless", wait)
    with pytest.raises(runtime.PaperlessAuthError, match="every user"):
        startup.connect_users(two_users)


def test_single_user_rejected_token_still_fails_fast(monkeypatch):
    def wait():
        raise runtime.PaperlessAuthError("rejected")

    monkeypatch.setattr(paperless_api, "wait_for_paperless", wait)
    with pytest.raises(runtime.PaperlessAuthError, match="rejected"):
        startup.connect_users([accounts.PaperlessUser("", "t")])


def test_startup_tag_errors_do_not_stop_the_worker(monkeypatch, two_users):
    import requests

    monkeypatch.setattr(paperless_api, "wait_for_paperless", lambda: None)

    def boom():
        raise requests.HTTPError("500")

    monkeypatch.setattr(startup, "ensure_model_tags_exist", boom)
    monkeypatch.setattr(startup, "warn_invisible_tags", lambda user: [])
    startup.connect_users(two_users)  # must not raise


def test_tag_visibility_check_survives_http_errors(monkeypatch, two_users):
    import requests

    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=requests.ConnectionError("x")))
    assert startup.warn_invisible_tags(two_users[0]) == []


def test_per_user_ai_key_without_ai_is_a_config_error(monkeypatch, two_users):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_BASE_URL", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_MODEL", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_API_KEY", None)
    errors = startup.validate_ai_config()
    assert any("AI_OCR_API_KEY_BOB" in e for e in errors), errors


def _tag_lookup(monkeypatch, results):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"results": results}
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=resp))


def test_duplicate_tag_names_resolve_to_the_same_id_every_time(monkeypatch, two_users, caplog):
    paperless_api._DUPLICATE_TAGS_WARNED.clear()
    vision.use_user(two_users[1])
    _tag_lookup(monkeypatch, [{"id": 40, "name": "to_ocr"}, {"id": 7, "name": "to_ocr"}])
    assert paperless_api.get_or_create_tag_id("to_ocr") == 7
    paperless_api._TAG_ID_CACHE.clear()
    _tag_lookup(monkeypatch, [{"id": 7, "name": "to_ocr"}, {"id": 40, "name": "to_ocr"}])
    assert paperless_api.get_or_create_tag_id("to_ocr") == 7
    assert caplog.text.count("exists 2 times") == 1  # warned once, not every run


def test_exact_spelling_still_wins_over_lower_id(monkeypatch):
    _tag_lookup(monkeypatch, [{"id": 1, "name": "To_OCR"}, {"id": 9, "name": "to_ocr"}])
    paperless_api._TAG_ID_CACHE.clear()
    assert paperless_api.get_or_create_tag_id("to_ocr") == 9
