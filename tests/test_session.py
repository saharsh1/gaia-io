"""Offline tests of gaia_io.session, using the fake archive."""

import dataclasses
import importlib
import os
import sys
import traceback

import pytest

import gaia_io.session
from fake_archive import SECRET_MARKER, FakeArchive, FakeHttpError
from gaia_io.errors import ArchiveError, CredentialsError
from gaia_io.products import release
from gaia_io.session import guarded_call, login, logout


def _clear_environment(monkeypatch):
    monkeypatch.delenv("GAIA_PASSWORD", raising=False)
    monkeypatch.delenv("GAIA_USER", raising=False)


def _login_with_fake(fake, **keyword_arguments):
    return login(
        release("DR4_RC3"),
        archive_factory=lambda tap_server, data_server: fake,
        **keyword_arguments,
    )


def test_guarded_call_returns_value():
    assert guarded_call(lambda a, b=1: a + b, 2, b=3) == 5


def test_failure_hides_server_text(capsys):
    def noisy_failure():
        print(SECRET_MARKER)
        print(SECRET_MARKER, file=sys.stderr)
        raise RuntimeError(SECRET_MARKER)

    with pytest.raises(ArchiveError) as caught:
        guarded_call(noisy_failure, retries=0)
    error = caught.value
    assert SECRET_MARKER not in str(error)
    captured = capsys.readouterr()
    assert SECRET_MARKER not in captured.out
    assert SECRET_MARKER not in captured.err
    assert error.__cause__ is None
    assert error.__suppress_context__ is True
    full_text = "".join(traceback.format_exception(error))
    assert SECRET_MARKER not in full_text


def test_failure_message_is_fixed():
    def plain_failure():
        raise RuntimeError("x")

    def http_failure():
        raise FakeHttpError("x", 500)

    with pytest.raises(ArchiveError) as plain:
        guarded_call(plain_failure, retries=0)
    assert str(plain.value) == "archive call failed: RuntimeError"
    with pytest.raises(ArchiveError) as http:
        guarded_call(http_failure, retries=0)
    assert str(http.value) == "archive call failed: FakeHttpError [HTTP 500]"


def _make_flaky_function(failures_before_success):
    state = {"count": 0}

    def flaky():
        state["count"] += 1
        if state["count"] <= failures_before_success:
            raise RuntimeError("transient")
        return "ok"

    return flaky


def test_retries_wait_doubles():
    waits = []
    result = guarded_call(_make_flaky_function(2), retries=2, sleep=waits.append)
    assert result == "ok"
    assert waits == [5.0, 10.0]


def test_too_few_retries_raises():
    waits = []
    with pytest.raises(ArchiveError):
        guarded_call(_make_flaky_function(2), retries=1, sleep=waits.append)


def test_chatter_on_success_is_swallowed(capsys):
    def noisy_success():
        print(SECRET_MARKER)
        print(SECRET_MARKER, file=sys.stderr)
        return 1

    assert guarded_call(noisy_success) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_login_by_environment(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "pw")
    monkeypatch.setenv("GAIA_USER", "someone")
    fake = FakeArchive()
    _login_with_fake(fake)
    assert fake.logged_in
    login_calls = [call for call in fake.calls if call["method"] == "login"]
    assert login_calls[0]["user"] == "someone"


def test_login_by_environment_without_user(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "pw")
    with pytest.raises(CredentialsError):
        _login_with_fake(FakeArchive())


def _write_credentials(path, text, mode):
    path.write_text(text)
    os.chmod(path, mode)
    return path


def test_login_by_file(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o600)
    fake = FakeArchive()
    _login_with_fake(fake, credentials_file=path)
    assert fake.logged_in
    assert fake.calls[0]["user"] == "someone"


def test_login_file_too_open(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o644)
    with pytest.raises(CredentialsError):
        _login_with_fake(FakeArchive(), credentials_file=path)


def test_login_file_one_line(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    path = _write_credentials(tmp_path / "creds", "someone\n", 0o600)
    with pytest.raises(CredentialsError):
        _login_with_fake(FakeArchive(), credentials_file=path)


def test_a_missing_file_leads_to_the_prompt_after_one_line(monkeypatch, tmp_path, capsys):
    _clear_environment(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "someone")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "pw")
    fake = FakeArchive(chatter=False)
    session = _login_with_fake(fake, credentials_file=tmp_path / "absent")
    assert fake.logged_in
    assert session.anonymous is False
    captured = capsys.readouterr()
    assert "credentials file was not found" in captured.err
    assert "absent" not in captured.err   # the note names no path
    assert captured.out == ""


def test_a_missing_file_without_a_prompt_is_refused_on_a_release_that_is_not_public(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    fake = FakeArchive()
    with pytest.raises(CredentialsError, match="not public"):
        _login_with_fake(fake, credentials_file=tmp_path / "absent", ask=False)
    assert [call for call in fake.calls if call["method"] == "login"] == []


def _public_release():
    """The DR4_RC3 record with public set to True: a stand-in for a released DR4."""
    return dataclasses.replace(release("DR4_RC3"), public=True)


def _login_public(fake, **keyword_arguments):
    return login(
        _public_release(),
        archive_factory=lambda tap_server, data_server: fake,
        **keyword_arguments,
    )


def test_anonymous_on_request_sends_no_login_even_with_credentials_at_hand(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "pw")
    monkeypatch.setenv("GAIA_USER", "someone")
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o600)
    fake = FakeArchive()
    session = _login_public(fake, how="anonymous", credentials_file=path)
    assert session.anonymous is True
    assert fake.calls == []
    assert repr(session) == "Session(release=DR4_RC3, anonymous)"


def test_no_credentials_and_no_prompt_gives_an_anonymous_session(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    fake = FakeArchive()
    session = _login_public(fake, ask=False)
    assert session.anonymous is True
    assert fake.calls == []
    # a named file that does not exist is passed over the same way
    session = _login_public(FakeArchive(), ask=False, credentials_file=tmp_path / "absent")
    assert session.anonymous is True


def test_an_empty_user_name_at_the_prompt_gives_an_anonymous_session(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "  ")

    def no_password_question(prompt=""):
        raise AssertionError("the password must not be asked for an anonymous session")

    monkeypatch.setattr("getpass.getpass", no_password_question)
    fake = FakeArchive()
    session = _login_public(fake)
    assert session.anonymous is True
    assert fake.calls == []


class _JupyterCannotAsk(NotImplementedError, RuntimeError):
    """Stands in for IPython's StdinNotImplementedError where IPython is not
    installed; the test below checks the real class where it is."""


def test_the_real_jupyter_error_is_one_the_login_reads_as_nobody_can_answer():
    ipython_error = pytest.importorskip("IPython.core.error")
    assert issubclass(ipython_error.StdinNotImplementedError, gaia_io.session._CANNOT_ASK_ERRORS)
    assert issubclass(_JupyterCannotAsk, gaia_io.session._CANNOT_ASK_ERRORS)


@pytest.mark.parametrize("error_class", [EOFError, OSError, _JupyterCannotAsk])
def test_where_nobody_can_answer_the_session_is_anonymous(monkeypatch, error_class):
    # a notebook run without a person raises Jupyter's error; a script with
    # no terminal raises EOFError
    _clear_environment(monkeypatch)

    def cannot_ask(prompt=""):
        raise error_class("no one is there")

    monkeypatch.setattr("builtins.input", cannot_ask)
    fake = FakeArchive()
    session = _login_public(fake)
    assert session.anonymous is True
    assert fake.calls == []


def test_where_nobody_can_answer_a_release_that_is_not_public_is_refused_cleanly(monkeypatch):
    _clear_environment(monkeypatch)

    def cannot_ask(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", cannot_ask)
    with pytest.raises(CredentialsError, match="not public"):
        _login_with_fake(FakeArchive())


def test_a_user_name_given_and_a_password_that_cannot_be_asked_is_a_clean_error(monkeypatch):
    _clear_environment(monkeypatch)

    def cannot_ask(prompt=""):
        raise _JupyterCannotAsk("no one is there")

    monkeypatch.setattr("getpass.getpass", cannot_ask)
    fake = FakeArchive()
    with pytest.raises(CredentialsError, match="cannot be asked"):
        _login_public(fake, user="someone")
    assert fake.calls == []


def test_credentials_still_win_on_a_public_release(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o600)
    fake = FakeArchive()
    session = _login_public(fake, credentials_file=path)
    assert session.anonymous is False
    assert fake.logged_in


def test_a_file_that_others_can_read_is_still_refused_on_a_public_release(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o644)
    with pytest.raises(CredentialsError):
        _login_public(FakeArchive(), credentials_file=path, ask=False)


def test_anonymous_is_refused_on_a_release_that_is_not_public(monkeypatch):
    _clear_environment(monkeypatch)
    fake = FakeArchive()
    with pytest.raises(CredentialsError, match="not public"):
        _login_with_fake(fake, how="anonymous")
    assert fake.calls == []


def test_an_unknown_way_is_refused_before_anything_is_built():
    built = []

    def factory(tap_server, data_server):
        built.append(1)
        return FakeArchive()

    with pytest.raises(ValueError, match="how must be one of"):
        login(release("DR4_RC3"), archive_factory=factory, how="cred")
    assert built == []


def test_stored_uses_the_file_and_puts_no_question(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)

    def no_question(prompt=""):
        raise AssertionError("how='stored' must not put a question")

    monkeypatch.setattr("builtins.input", no_question)
    monkeypatch.setattr("getpass.getpass", no_question)
    path = _write_credentials(tmp_path / "creds", "someone\npw\n", 0o600)
    fake = FakeArchive()
    session = _login_with_fake(fake, how="stored", credentials_file=path)
    assert fake.logged_in and session.anonymous is False


def test_stored_with_nothing_stored_is_an_error_and_never_anonymous(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)

    def no_question(prompt=""):
        raise AssertionError("how='stored' must not put a question")

    monkeypatch.setattr("builtins.input", no_question)
    fake = FakeArchive()
    with pytest.raises(CredentialsError, match="no stored credentials"):
        _login_public(fake, how="stored", credentials_file=tmp_path / "absent")
    with pytest.raises(CredentialsError, match="no stored credentials"):
        _login_public(fake, how="stored")
    assert fake.calls == []


def test_typed_asks_even_when_credentials_are_stored(monkeypatch, tmp_path):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "stored-pw")
    monkeypatch.setenv("GAIA_USER", "stored-user")
    path = _write_credentials(tmp_path / "creds", "file-user\nfile-pw\n", 0o600)
    monkeypatch.setattr("builtins.input", lambda prompt="": "typed-user")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "typed-pw")
    fake = FakeArchive()
    session = _login_with_fake(fake, how="typed", credentials_file=path)
    assert session.anonymous is False
    login_calls = [call for call in fake.calls if call["method"] == "login"]
    assert login_calls[0]["user"] == "typed-user"


def test_typed_with_an_empty_user_name_is_an_error_and_never_anonymous(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    fake = FakeArchive()
    with pytest.raises(CredentialsError, match="no user name was typed"):
        _login_public(fake, how="typed")
    assert fake.calls == []


def test_typed_without_a_prompt_is_an_error(monkeypatch):
    _clear_environment(monkeypatch)
    with pytest.raises(CredentialsError, match="needs a prompt"):
        _login_public(FakeArchive(), how="typed", ask=False)


def test_logout_of_an_anonymous_session_sends_nothing():
    fake = FakeArchive()
    session = gaia_io.session.Session(fake, _public_release(), anonymous=True)
    logout(session)
    assert fake.calls == []


def test_the_packaged_pre_release_record_is_not_public():
    assert release("DR4_RC3").public is False


def test_login_by_prompt_empty_password(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "someone")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "")
    with pytest.raises(CredentialsError):
        _login_with_fake(FakeArchive())


def test_login_by_prompt_works(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "someone")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "pw")
    fake = FakeArchive()
    _login_with_fake(fake)
    assert fake.logged_in


def test_no_credentials_without_ask_is_refused_on_a_release_that_is_not_public(monkeypatch):
    _clear_environment(monkeypatch)
    with pytest.raises(CredentialsError, match="not public"):
        _login_with_fake(FakeArchive(), ask=False)


def test_wrong_password(monkeypatch, capsys):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "wrong")
    monkeypatch.setenv("GAIA_USER", "someone")
    with pytest.raises(ArchiveError) as caught:
        _login_with_fake(FakeArchive())
    assert str(caught.value) == "archive call failed: FakeHttpError [HTTP 401]"
    captured = capsys.readouterr()
    assert SECRET_MARKER not in captured.out
    assert SECRET_MARKER not in captured.err


class _SignedInFake(FakeArchive):
    """A fake with the flag of the real client; it says it is signed in."""

    _TapPlus__isLoggedIn = True


class _RefusingFake(FakeArchive):
    """A fake that refuses the login as astroquery does: no error, flag False."""

    _TapPlus__isLoggedIn = False

    def login(self, user=None, password=None, credentials_file=None):
        self._speak()
        self.calls.append({"method": "login", "user": user})


def test_an_accepted_login_returns_a_session(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "test-password-unique")
    monkeypatch.setenv("GAIA_USER", "someone")
    session = _login_with_fake(_SignedInFake())
    assert not session.anonymous


def test_a_refused_login_without_an_error_raises(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "test-password-unique")
    monkeypatch.setenv("GAIA_USER", "someone")
    with pytest.raises(ArchiveError) as caught:
        _login_with_fake(_RefusingFake())
    assert str(caught.value) == gaia_io.session.LOGIN_REFUSED_MESSAGE


def test_the_message_of_a_refused_login_holds_no_credential(monkeypatch, capsys):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "test-password-unique")
    monkeypatch.setenv("GAIA_USER", "someone-unique")
    with pytest.raises(ArchiveError) as caught:
        _login_with_fake(_RefusingFake())
    text = repr(caught.value) + str(caught.value)
    assert "test-password-unique" not in text
    assert "someone-unique" not in text
    assert SECRET_MARKER not in text
    captured = capsys.readouterr()
    assert SECRET_MARKER not in captured.out + captured.err
    assert caught.value.__cause__ is None


def test_an_anonymous_session_is_not_checked_for_a_login():
    session = _login_public(_RefusingFake(), ask=False, how="anonymous")
    assert session.anonymous


def test_password_is_not_kept(monkeypatch):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "hunter2-unique")
    monkeypatch.setenv("GAIA_USER", "someone")
    fake = FakeArchive()
    session = _login_with_fake(fake)
    assert "hunter2-unique" not in repr(session)
    assert "hunter2-unique" not in str(vars(session))
    assert "hunter2-unique" not in repr(fake.calls)
    assert repr(session) == "Session(release=DR4_RC3)"


def test_logout():
    fake = FakeArchive()
    fake.logged_in = True
    session = gaia_io.session.Session(fake, release("DR4_RC3"))
    logout(session)
    assert fake.logged_in is False


def test_logout_swallows_error():
    class FailingArchive(FakeArchive):
        def logout(self):
            raise RuntimeError(SECRET_MARKER)

    session = gaia_io.session.Session(FailingArchive(), release("DR4_RC3"))
    logout(session)


def test_chatter_of_the_archive_factory_is_swallowed(monkeypatch, capsys):
    _clear_environment(monkeypatch)
    monkeypatch.setenv("GAIA_PASSWORD", "pw")
    monkeypatch.setenv("GAIA_USER", "someone")
    fake = FakeArchive(chatter=False)

    def noisy_factory(tap_server, data_server):
        print(SECRET_MARKER)
        print(SECRET_MARKER, file=sys.stderr)
        return fake

    login(release("DR4_RC3"), archive_factory=noisy_factory)
    captured = capsys.readouterr()
    assert SECRET_MARKER not in captured.out
    assert SECRET_MARKER not in captured.err
    assert fake.logged_in


def test_failing_archive_factory_raises_archive_error(monkeypatch):
    _clear_environment(monkeypatch)

    def failing_factory(tap_server, data_server):
        raise RuntimeError(SECRET_MARKER)

    with pytest.raises(ArchiveError) as caught:
        login(release("DR4_RC3"), archive_factory=failing_factory)
    assert SECRET_MARKER not in str(caught.value)


def test_import_does_not_import_astroquery():
    was_absent = "astroquery.gaia" not in sys.modules
    importlib.reload(gaia_io.session)
    if was_absent:
        assert "astroquery.gaia" not in sys.modules
