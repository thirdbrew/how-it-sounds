import stat
import sys

import pytest

from how_it_sounds import cli, config, files


def test_save_load_and_remove():
    config.save(url="http://127.0.0.1:8080", name="m", check={"passed": True})
    assert config.load()["name"] == "m"
    config.save(name=None)
    assert "name" not in config.load()
    assert config.config_file().stat().st_mode & 0o077 == 0 or sys.platform == "win32"


def test_environment_wins(monkeypatch):
    config.save(url="http://127.0.0.1:8080", name="saved", check={"passed": True}, key="a")
    monkeypatch.setenv("HOW_IT_SOUNDS_MODEL", "other")
    monkeypatch.setenv("HOW_IT_SOUNDS_KEY", "b")
    assert (config.load()["name"], config.load()["key"]) == ("other", "b")
    assert config.saved()["name"] == "saved"


def test_another_address_drops_what_belonged_to_the_saved_one(monkeypatch):
    config.save(url="http://127.0.0.1:8080", name="saved", check={"a": 1}, allow_remote=True)
    monkeypatch.setenv("HOW_IT_SOUNDS_URL", "http://192.168.1.20:8080")
    loaded = config.load()
    assert loaded["url"] == "http://192.168.1.20:8080"
    assert not {"name", "check", "allow_remote"} & set(loaded)


def test_folders_per_platform(monkeypatch, tmp_path):
    monkeypatch.delenv("HOW_IT_SOUNDS_CONFIG_DIR")
    monkeypatch.delenv("HOW_IT_SOUNDS_CACHE_DIR")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "s"))
    assert config.cache_dir() == tmp_path / "c" / "how-it-sounds"
    assert config.config_dir() == tmp_path / "s" / "how-it-sounds"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert config.cache_dir().parts[-3:] == ("Library", "Caches", "how-it-sounds")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "l"))
    assert config.cache_dir() == tmp_path / "l" / "how-it-sounds" / "Cache"


def test_the_saved_key_stays_with_the_saved_address(monkeypatch):
    config.save(url="http://127.0.0.1:8080", key="SECRET")
    monkeypatch.setenv("HOW_IT_SOUNDS_URL", "http://127.0.0.1:8080/v1")
    assert config.load()["key"] == "SECRET"  # the same server, written another way
    monkeypatch.setenv("HOW_IT_SOUNDS_URL", "http://127.0.0.1:8081")
    assert "key" not in config.load()
    monkeypatch.setenv("HOW_IT_SOUNDS_KEY", "given")
    assert config.load()["key"] == "given"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such modes")
def test_folders_and_files_are_private():
    config.save(name="m")
    assert stat.S_IMODE(config.config_dir().stat().st_mode) == 0o700
    assert stat.S_IMODE(config.config_file().stat().st_mode) == 0o600
    folder = config.cache_folder("results")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(config.cache_dir().stat().st_mode) == 0o700
    files.write_private(folder / "a.json", "{}")
    assert stat.S_IMODE((folder / "a.json").stat().st_mode) == 0o600


def test_a_folder_the_user_chose_keeps_its_own_mode(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    monkeypatch.setenv("HOW_IT_SOUNDS_CACHE_DIR", str(shared))
    monkeypatch.setenv("HOW_IT_SOUNDS_CONFIG_DIR", str(shared))
    folder = config.cache_folder("results")
    config.save(name="m")
    assert folder == shared / "how-it-sounds" / "results"
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755
    assert stat.S_IMODE(folder.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


def test_a_file_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    files.write_private(target, '{"a": 1}')

    def full_disk(*args):
        raise OSError("no space left")

    monkeypatch.setattr(files.Path, "replace", full_disk)
    with pytest.raises(OSError, match="no space"):
        files.write_private(target, '{"a": 2}')
    assert files.read_json(target) == {"a": 1}
    assert [p.name for p in tmp_path.glob("a.json*")] == ["a.json"]


def test_a_damaged_file_is_ignored(tmp_path):
    target = tmp_path / "a.json"
    assert files.read_json(target) is None
    for damaged in ('{"0": {"ev', "[1, 2]", "", "\x00"):
        target.write_text(damaged)
        assert files.read_json(target) is None


def test_clear_empties_only_what_this_tool_made(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    (home / "photos").mkdir(parents=True)
    (home / "photos" / "cat.jpg").write_text("x")
    (home / "notes.txt").write_text("x")
    for name in ("models", "work"):  # the user's own, under the names we use
        (home / name).mkdir()
        (home / name / "mine").write_text("x")
    monkeypatch.setenv("HOW_IT_SOUNDS_CACHE_DIR", str(home))
    for name in ("audio", "results", "work", "models"):
        files.write_private(config.cache_folder(name) / "f", "12345")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("x")
    (config.cache_folder("work") / "link").symlink_to(outside)
    config.save(name="m")
    cli.main(["clear"])
    assert "20 bytes" in capsys.readouterr().out
    kept = ["how-it-sounds", "models", "notes.txt", "photos", "work"]
    assert sorted(p.name for p in home.iterdir()) == kept
    assert (home / "models" / "mine").exists() and (home / "work" / "mine").exists()
    assert [p.name for p in config.cache_dir().iterdir()] == ["run.lock"]
    assert (home / "photos" / "cat.jpg").exists() and (outside / "keep").exists()
    assert config.saved() == {"name": "m"}


def test_clear_does_not_follow_a_link(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("x")
    config.cache_folder("audio")
    (config.cache_dir() / "results").symlink_to(outside)
    cli.main(["clear"])
    assert (outside / "keep").exists()
    assert not (config.cache_dir() / "results").exists()
