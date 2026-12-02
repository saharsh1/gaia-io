"""Log in to the Gaia archive and guard every call to it.

Contract
--------
login(release, user=None, credentials_file=None, ask=True,
      archive_factory=None, how="auto") -> Session
    Opens a session on the servers of the release record.  ``how`` names
    the way: "stored" (only what is stored; an error if nothing is),
    "typed" (always a question, whatever is stored), "anonymous" (no
    credentials are looked for or sent), or "auto", the default.  With
    "auto" the password comes from, in this order:
      1. the environment variable GAIA_PASSWORD (the user is the ``user``
         argument or the environment variable GAIA_USER);
      2. the credentials file the caller names (two lines: user, password;
         it must be readable by its owner only), if the file exists;
      3. a prompt, when ``ask`` is True: the user name, then the password.
         An empty user name (the Enter key alone) asks for an anonymous
         session.  A named file that does not exist leads here too, after
         one line that says so.  Where nobody can answer (a notebook run
         without a person, a script with no terminal) the question counts
         as an empty user name.
      4. else an anonymous session.
    An anonymous session is opened only on a release whose record says
    ``public = true``; on any other release the call raises
    CredentialsError before any login call.

logout(session) -> None
    Best effort: an archive error on logout is swallowed.

guarded_call(function, *args, retries=2, wait_s=5.0, sleep=time.sleep,
             **kwargs)
    Calls the function with stdout and stderr captured and thrown away,
    retries a failure, and on the last failure raises ArchiveError.

Session
    The archive client, the release record, and whether the session is
    anonymous.  It holds no user name and no password.

Rules
-----
- The password is never stored, written, logged, returned or put in an
  exception.  It is a local variable of ``login`` and nothing else.
- Every archive call of the package goes through ``guarded_call`` here.
  The real archive client prints account details; the capture drops them.
  On an error the raised ArchiveError carries a fixed message, the error
  class name and, when there is one, the HTTP status integer.  The server's
  own text is dropped: it can carry the account name, e-mail and IP
  address.  The original exception is not chained.
- ``astroquery`` is imported only inside the function that builds the real
  archive client, never when this module is imported.
"""

import contextlib
import getpass
import io
import os
import re
import stat
import sys
import time
from dataclasses import dataclass
from typing import Any

from gaia_io.errors import ArchiveError, CredentialsError
from gaia_io.products import ReleaseRecord


@dataclass(frozen=True)
class Session:
    """An open archive session.

    archive : the archive client (astroquery GaiaClass, or a test double).
    release : the ReleaseRecord the session was opened on.
    anonymous : True if no credentials were sent (no account; the archive's
        limits for anonymous users apply).
    """

    archive: Any
    release: ReleaseRecord
    anonymous: bool = False

    def __repr__(self) -> str:
        if self.anonymous:
            return f"Session(release={self.release.name}, anonymous)"
        return f"Session(release={self.release.name})"


def guarded_call(
    function,
    *args,
    retries=2,
    wait_s=5.0,
    sleep=None,
    **kwargs,
):
    """Call ``function(*args, **kwargs)`` with its console output thrown away.

    Inputs
    ------
    function : the callable to run.
    args, kwargs : passed to the callable unchanged.
    retries : number of extra attempts after the first failure (int).
    wait_s : seconds to wait before the first retry (float); the wait doubles
        for each later retry.
    sleep : the waiting function; None means ``time.sleep``, looked up when
        the call is made; tests pass a recorder.

    Returns
    -------
    The return value of ``function``.

    Raises
    ------
    ArchiveError, with the message "archive call failed: <ErrorClassName>"
    and, if the error carries an integer HTTP status, " [HTTP <status>]".
    No other text of the original error is used or chained.
    KeyboardInterrupt and SystemExit pass through.
    """
    if sleep is None:
        sleep = time.sleep
    failure_message = ""
    total_attempts = 1 + retries
    for attempt_index in range(total_attempts):
        captured_out = io.StringIO()
        captured_err = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured_out):
                with contextlib.redirect_stderr(captured_err):
                    return function(*args, **kwargs)
        except Exception as error:
            failure_message = _failure_message(error)
        # The captured text is dropped here, on success paths and failures.
        is_last_attempt = attempt_index == total_attempts - 1
        if not is_last_attempt:
            sleep(wait_s * 2**attempt_index)
    # Raised outside the except block, so no exception is chained as context.
    raise ArchiveError(failure_message) from None


def _failure_message(error: Exception) -> str:
    """Return the fixed message for an error: class name and HTTP status only.

    The status is taken from ``error.response.status_code``, else from
    ``error.code`` (urllib), else from the text of the error when that text
    is a bare three-digit number or begins with ``Error NNN`` (astroquery
    raises both forms of HTTPError).  Only the number is used; no other
    text of the error: it can hold the account name.

    Inputs: the exception.  Returns: the message string.
    """
    message = f"archive call failed: {type(error).__name__}"
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int):
        status_code = getattr(error, "code", None)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        error_text = str(error).strip()
        bare_number = re.fullmatch(r"[1-5][0-9][0-9]", error_text)
        error_and_number = re.match(r"Error ([1-5][0-9][0-9])\b", error_text)
        if bare_number is not None:
            status_code = int(error_text)
        elif error_and_number is not None:
            status_code = int(error_and_number.group(1))
        else:
            status_code = None
    if status_code is not None:
        message = f"{message} [HTTP {status_code}]"
    return message


def _real_archive_factory(tap_server: str, data_server: str):
    """Build the real astroquery archive client.

    Inputs: the TAP server URL and the data server URL.
    Returns: an astroquery GaiaClass.  astroquery is imported here only.
    """
    from astroquery.gaia import GaiaClass

    return GaiaClass(gaia_tap_server=tap_server, gaia_data_server=data_server)


def _read_credentials_file(credentials_file) -> tuple[str, str]:
    """Read user and password from a two-line file readable by its owner only.

    Inputs: the path of the file.
    Returns: (user, password).
    """
    path = os.fspath(credentials_file)
    if not os.path.exists(path):
        raise CredentialsError("credentials file not found")
    permission_bits = stat.S_IMODE(os.stat(path).st_mode)
    if permission_bits & 0o077 != 0:
        raise CredentialsError("credentials file must be readable by its owner only")
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    if len(lines) < 2:
        raise CredentialsError("credentials file must have two lines: user, password")
    user = lines[0].rstrip("\r\n")
    password = lines[1].rstrip("\r\n")
    return user, password


# The ways to log in that ``login(how=...)`` accepts.
LOGIN_WAYS = ("auto", "stored", "typed", "anonymous")

# What Python raises when a question cannot be asked: a closed input
# (EOFError), Jupyter without a person (its StdinNotImplementedError is a
# NotImplementedError), a broken terminal (OSError).
_CANNOT_ASK_ERRORS = (EOFError, NotImplementedError, OSError)


# The fixed message of a refused login: no user name, no password, no server text.
LOGIN_REFUSED_MESSAGE = "the archive did not accept the login: the session is not signed in"

# The flag of the astroquery TAP client (``TapPlus.__isLoggedIn``, name-mangled
# by Python).  It is set True only when the server sent a session cookie, and
# set False again when the login fails or the data server refuses.  There is
# no public accessor and no request needed.  Read in astroquery
# utils/tap/core.py, ``TapPlus.__dologin`` (versions 0.4.11 and 0.4.12.dev).
_SIGNED_IN_FLAG = "_TapPlus__isLoggedIn"


def _archive_says_not_signed_in(archive) -> bool:
    """Return True if the archive client says it is not signed in.

    The real client sets a flag after the login call (see ``_SIGNED_IN_FLAG``).
    A client without that flag (a test double, or an astroquery that renamed
    it) cannot be checked: the answer is then False, as before this check.
    No request is sent.

    Inputs: the archive client.  Returns: bool.
    """
    flag = getattr(archive, _SIGNED_IN_FLAG, None)
    return flag is False


def _ask_user_name() -> str:
    """Ask for the archive user name; return "" if the answer is empty or nobody can answer.

    A question cannot be asked in a notebook that runs without a person
    (nbconvert, papermill) or in a script with no terminal: Python then
    raises an input error.  A closed input raises EOFError; Jupyter raises
    its StdinNotImplementedError, which is a NotImplementedError; a broken
    terminal raises an OSError.  Each is read as "no user name", like the
    Enter key alone, so the login goes on to an anonymous session.

    Inputs: none.  Returns: the user name without surrounding spaces, or "".
    """
    try:
        answer = input("Gaia archive user (Enter alone: anonymous): ")
    except _CANNOT_ASK_ERRORS:
        return ""
    return answer.strip()


def _ask_password() -> str:
    """Ask for the archive password, hidden as it is typed.

    Inputs: none.  Returns: the password (a local value of ``login`` only).
    Raises CredentialsError if nobody can answer or the answer is empty.
    """
    try:
        answer = getpass.getpass("Gaia archive password: ")
    except _CANNOT_ASK_ERRORS:
        # nobody can answer (a notebook run without a person, no terminal)
        raise CredentialsError("the password cannot be asked for here") from None
    if not answer:
        raise CredentialsError("empty password")
    return answer


def login(
    release: ReleaseRecord,
    user=None,
    credentials_file=None,
    ask=True,
    archive_factory=None,
    how="auto",
) -> Session:
    """Open an archive session, with an account or anonymous.

    Inputs
    ------
    release : the ReleaseRecord that names the servers.
    user : the archive user name, or None.
    credentials_file : path of a two-line file (user, password) with owner-only
        permissions, or None.  A file that does not exist is passed over.
    ask : if True, the login may put a question (user name, password).
    archive_factory : ``archive_factory(tap_server, data_server)`` returns the
        archive client; None builds the real astroquery client.
    how : the way to log in, one of LOGIN_WAYS:
        "auto"      the first that applies: stored, then typed (when ``ask``
                    is True; an empty user name asks for anonymous), then
                    anonymous;
        "stored"    the environment variables, or else the credentials file;
                    no question, never anonymous; an error if nothing is
                    stored;
        "typed"     always a question for the user name (unless ``user`` is
                    given) and the password; what is stored is not looked at;
        "anonymous" no credentials are looked for or sent.

    Returns
    -------
    A Session; ``session.anonymous`` says which kind.  The password is not
    kept anywhere.

    Raises
    ------
    ValueError for an unknown ``how``.  CredentialsError when the credentials
    are unusable (a file that others can read, an empty password), when the
    way asked for cannot be followed (nothing stored for "stored"; no prompt
    or no answer for "typed"), or when the session would be anonymous and
    the release is not public.  ArchiveError when the archive call fails
    (message: class name and HTTP status only), or when the call returns
    without an error but the client says it is not signed in (astroquery
    does this for a refused login); the message is then fixed and holds no
    user name and no server text.  A client that has no such flag, such as a
    test double, is not checked.
    """
    if how not in LOGIN_WAYS:
        raise ValueError('how must be one of "auto", "stored", "typed", "anonymous"')
    if archive_factory is None:
        archive_factory = _real_archive_factory
    # The real client prints text when it is created; the guard drops it.
    archive = guarded_call(
        archive_factory, release.tap_server, release.data_server, retries=0
    )

    # step 1, find the credentials in the way asked for; login_user stays
    # None for an anonymous session
    login_user = None
    login_password = None
    environment_password = os.environ.get("GAIA_PASSWORD", "")
    file_exists = credentials_file is not None and os.path.exists(os.fspath(credentials_file))
    look_at_stored = how in ("auto", "stored")
    if how == "anonymous":
        pass
    elif look_at_stored and environment_password:
        login_user = user or os.environ.get("GAIA_USER")
        if not login_user:
            raise CredentialsError("GAIA_PASSWORD is set but no user was given")
        login_password = environment_password
    elif look_at_stored and file_exists:
        login_user, login_password = _read_credentials_file(credentials_file)
    elif how == "stored":
        raise CredentialsError(
            'how="stored": no stored credentials were found '
            "(no environment variables, and no credentials file that exists)"
        )
    elif how == "typed":
        if not ask:
            raise CredentialsError('how="typed" needs a prompt, and ask is False')
        # what is stored is not looked at: the user name is the argument or is typed
        login_user = user or _ask_user_name()
        if not login_user:
            raise CredentialsError('how="typed": no user name was typed')
        login_password = _ask_password()
    elif ask:
        # how == "auto", nothing stored: ask; an empty user name means anonymous
        if credentials_file is not None:
            # the note goes to stderr and names no path
            print("gaia-io: the credentials file was not found; type the credentials.", file=sys.stderr)
        login_user = user or os.environ.get("GAIA_USER")
        if not login_user:
            login_user = _ask_user_name()
        if login_user:
            login_password = _ask_password()
        else:
            login_user = None

    # step 2, an anonymous session: only on a public release, and no login call
    if login_user is None:
        if not release.public:
            raise CredentialsError(
                "no credentials were given, and this release is not public: "
                "an anonymous session cannot read it"
            )
        return Session(archive, release, anonymous=True)

    # step 3, a session with an account
    guarded_call(archive.login, user=login_user, password=login_password, retries=0)
    # step 4, the real client returns from a refused login without an error
    # and goes on as an anonymous user: ask it whether it is signed in
    if _archive_says_not_signed_in(archive):
        raise ArchiveError(LOGIN_REFUSED_MESSAGE)
    return Session(archive, release)


def logout(session: Session) -> None:
    """Close an archive session, best effort.

    Inputs: the Session.  Returns: None.  An ArchiveError is swallowed.
    An anonymous session was never logged in: nothing is sent.
    """
    if session.anonymous:
        return
    try:
        guarded_call(session.archive.logout, retries=0)
    except ArchiveError:
        pass
