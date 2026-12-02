"""The exceptions gaia-io raises."""


class GaiaIOError(Exception):
    """Base class of every gaia-io exception."""


class ArchiveError(GaiaIOError):
    """The Gaia archive refused, failed or answered unexpectedly."""


class SpecificationError(GaiaIOError):
    """A specification table is wrong, or a name is not in it."""


class StoreError(GaiaIOError):
    """The local data store cannot do what was asked."""


class CredentialsError(GaiaIOError):
    """Credentials are missing or were rejected."""
