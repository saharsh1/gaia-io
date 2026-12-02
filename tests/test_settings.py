from pathlib import Path

import pytest

from gaia_io import settings
from gaia_io.errors import SpecificationError, StoreError


def _point_search_at(monkeypatch, files):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: list(files))


def test_the_three_places_searched_and_their_order(monkeypatch, tmp_path):
    work_folder = tmp_path / "work"
    home_folder = tmp_path / "home"
    work_folder.mkdir()
    monkeypatch.chdir(work_folder)
    monkeypatch.setattr(Path, "home", lambda: home_folder)
    places = settings._candidate_settings_files()
    assert len(places) == 3
    assert places[0] == Path.cwd() / settings.SETTINGS_FILE_NAME
    assert places[1].parent == Path(settings.__file__).resolve().parents[2]
    assert places[2] == home_folder / ".config" / "gaia-io" / settings.SETTINGS_FILE_NAME


def test_the_user_folder_serves_when_no_other_place_has_a_file(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_DATA_ROOT", raising=False)
    user_file = tmp_path / "home" / ".config" / "gaia-io" / settings.SETTINGS_FILE_NAME
    user_file.parent.mkdir(parents=True)
    user_file.write_text('[store]\ndata_root = "/from/user/folder"\n', encoding="utf-8")
    _point_search_at(monkeypatch, [tmp_path / "work" / "missing.toml", tmp_path / "repo" / "missing.toml", user_file])
    assert settings.data_root() == Path("/from/user/folder")


def test_environment_variable_wins_and_expands_tilde(monkeypatch, tmp_path):
    settings_file = tmp_path / "gaia_io.local.toml"
    settings_file.write_text('[store]\ndata_root = "/from/file"\n', encoding="utf-8")
    _point_search_at(monkeypatch, [settings_file])
    monkeypatch.setenv("GAIA_IO_DATA_ROOT", "~/some_root")
    assert settings.data_root() == Path("~/some_root").expanduser()


def test_settings_file_is_used_without_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_DATA_ROOT", raising=False)
    settings_file = tmp_path / "gaia_io.local.toml"
    wanted = tmp_path / "the_root"
    settings_file.write_text(f'[store]\ndata_root = "{wanted}"\n', encoding="utf-8")
    _point_search_at(monkeypatch, [tmp_path / "missing.toml", settings_file])
    assert settings.data_root() == wanted


def test_settings_file_without_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_DATA_ROOT", raising=False)
    settings_file = tmp_path / "gaia_io.local.toml"
    settings_file.write_text("[other]\nx = 1\n", encoding="utf-8")
    _point_search_at(monkeypatch, [settings_file])
    with pytest.raises(StoreError):
        settings.data_root()


def test_nothing_set_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_DATA_ROOT", raising=False)
    _point_search_at(monkeypatch, [tmp_path / "missing.toml"])
    with pytest.raises(StoreError):
        settings.data_root()


def _write_settings(folder, content: str) -> Path:
    settings_file = folder / "gaia_io.local.toml"
    settings_file.write_text(content, encoding="utf-8")
    return settings_file


def test_credentials_environment_variable_wins(monkeypatch, tmp_path):
    settings_file = _write_settings(tmp_path, '[credentials]\nfile = "from_file.txt"\n')
    _point_search_at(monkeypatch, [settings_file])
    monkeypatch.setenv("GAIA_IO_CREDENTIALS_FILE", "~/from_environment.txt")
    assert settings.credentials_file() == Path("~/from_environment.txt").expanduser()


def test_credentials_relative_path_is_relative_to_the_settings_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)
    settings_folder = tmp_path / "config_folder"
    settings_folder.mkdir()
    settings_file = _write_settings(settings_folder, '[credentials]\nfile = "secret.txt"\n')
    _point_search_at(monkeypatch, [settings_file])
    assert settings.credentials_file() == settings_folder / "secret.txt"


def test_credentials_absolute_path_is_kept(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)
    absolute_path = tmp_path / "elsewhere" / "secret.txt"
    settings_file = _write_settings(tmp_path, f'[credentials]\nfile = "{absolute_path}"\n')
    _point_search_at(monkeypatch, [settings_file])
    assert settings.credentials_file() == absolute_path


def test_credentials_empty_string_or_missing_table_gives_none(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)
    settings_file = _write_settings(tmp_path, '[credentials]\nfile = ""\n')
    _point_search_at(monkeypatch, [settings_file])
    assert settings.credentials_file() is None

    settings_file.write_text('[store]\ndata_root = "/x"\n', encoding="utf-8")
    assert settings.credentials_file() is None


def test_release_environment_variable_wins(monkeypatch, tmp_path):
    settings_file = _write_settings(tmp_path, '[archive]\nrelease = "FROM_FILE"\n')
    _point_search_at(monkeypatch, [settings_file])
    monkeypatch.setenv("GAIA_IO_RELEASE", "FROM_ENVIRONMENT")
    assert settings.release_name() == "FROM_ENVIRONMENT"


def test_release_from_the_settings_file(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_RELEASE", raising=False)
    settings_file = _write_settings(tmp_path, '[archive]\nrelease = "FROM_FILE"\n')
    _point_search_at(monkeypatch, [settings_file])
    assert settings.release_name() == "FROM_FILE"


def test_release_falls_back_to_the_only_packaged_release(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_RELEASE", raising=False)
    settings_file = _write_settings(tmp_path, '[archive]\nrelease = ""\n')
    _point_search_at(monkeypatch, [settings_file])
    monkeypatch.setattr(settings.products, "release_names", lambda: ["ONLY_ONE"])
    assert settings.release_name() == "ONLY_ONE"


def _no_default_release():
    raise SpecificationError("exactly one release record must be marked default")


def test_release_unset_with_several_releases_and_no_default_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_RELEASE", raising=False)
    _point_search_at(monkeypatch, [tmp_path / "missing.toml"])
    monkeypatch.setattr(settings.products, "release_names", lambda: ["A", "B"])
    monkeypatch.setattr(settings.products, "default_release_name", _no_default_release)
    with pytest.raises(StoreError, match="no release is set"):
        settings.release_name()


def test_release_unset_with_several_releases_gives_the_default(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_RELEASE", raising=False)
    _point_search_at(monkeypatch, [tmp_path / "missing.toml"])
    assert len(settings.products.release_names()) > 1
    assert settings.release_name() == "DR4"


def test_credentials_without_a_settings_file_gives_none(monkeypatch, tmp_path):
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)
    _point_search_at(monkeypatch, [tmp_path / "missing.toml"])
    assert settings.credentials_file() is None
