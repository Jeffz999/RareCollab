from RareCollab import Setup


def _fake_which(present):
    def which(name, path=None):
        return present.get(name)

    return which


def test_prefers_apptainer(monkeypatch):
    monkeypatch.setattr(Setup, "_login_env", lambda *modules: {})
    monkeypatch.setattr(
        Setup.shutil,
        "which",
        _fake_which({"apptainer": "/opt/bin/apptainer", "singularity": "/opt/bin/singularity"}),
    )
    assert Setup._container_exec() == "/opt/bin/apptainer"


def test_falls_back_to_singularity(monkeypatch):
    monkeypatch.setattr(Setup, "_login_env", lambda *modules: {})
    monkeypatch.setattr(Setup.shutil, "which", _fake_which({"singularity": "/opt/bin/singularity"}))
    assert Setup._container_exec() == "/opt/bin/singularity"


def test_explicit_path_unchanged(monkeypatch):
    monkeypatch.setattr(Setup, "_login_env", lambda *modules: {})
    monkeypatch.setattr(Setup.shutil, "which", _fake_which({}))
    assert Setup._container_exec(container_exec="/x/apptainer") == "/x/apptainer"
