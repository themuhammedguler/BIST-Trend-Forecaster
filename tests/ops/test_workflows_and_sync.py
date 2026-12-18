"""GitHub Actions workflow YAML ve scripts/sync_hf.py dayanıklılık testleri."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from scripts import sync_hf

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def test_all_github_workflows_are_valid_yaml():
    """Tüm .github/workflows/*.yml dosyaları geçerli YAML olmalı ve temel alanları içermeli."""
    workflow_files = sorted(WORKFLOWS_DIR.glob("*.yml"))
    assert len(workflow_files) == 4

    for wf in workflow_files:
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"{wf.name} dict olarak ayrıştırılamadı"
        assert "name" in parsed, f"{wf.name} içinde 'name' eksik"
        # PyYAML 1.1 'on' anahtarını True olarak parse edebilir
        assert "on" in parsed or True in parsed, f"{wf.name} içinde 'on' eksik"
        assert "jobs" in parsed and parsed["jobs"], f"{wf.name} içinde 'jobs' eksik"
        for job_name, job_cfg in parsed["jobs"].items():
            assert "timeout-minutes" in job_cfg, (
                f"{wf.name}::{job_name} için timeout-minutes tanımlı olmalı"
            )


def test_sync_hf_redact_masks_secret():
    """HF_TOKEN hata mesajlarından tamamen maskelenmeli."""
    secret = "hf_super_secret_token_123"
    raw = f"fatal: authentication failed for https://user:{secret}@huggingface.co/spaces/foo"
    masked = sync_hf._redact(raw, secret)
    assert secret not in masked
    assert "***" in masked


def test_sync_hf_works_from_fresh_clone_missing_space_head(tmp_path, monkeypatch):
    """GitHub Actions gibi space_head nesnesine sahip olmayan taze klondan senkronizasyon."""
    env = {
        "GIT_AUTHOR_NAME": "Test Bot",
        "GIT_AUTHOR_EMAIL": "bot@example.com",
        "GIT_COMMITTER_NAME": "Test Bot",
        "GIT_COMMITTER_EMAIL": "bot@example.com",
    }

    # 1) Bare HF Space remote oluştur (ayrı geçmişe sahip)
    space_bare = tmp_path / "space.git"
    subprocess.check_call(["git", "init", "--bare", "-b", "main", str(space_bare)])

    space_seed = tmp_path / "space_seed"
    subprocess.check_call(["git", "clone", str(space_bare), str(space_seed)])
    (space_seed / "README.md").write_text("---\ntitle: Old\n---\n\nOld body\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(space_seed), "add", "README.md"])
    subprocess.check_call(
        ["git", "-C", str(space_seed), "commit", "-m", "initial space"],
        env=env,
    )
    subprocess.check_call(["git", "-C", str(space_seed), "push", "origin", "main"])

    # 2) Ayrı bir GitHub çalışma klonu oluştur (space_head bu klonda HİÇ YOK!)
    gh_repo = tmp_path / "gh_repo"
    subprocess.check_call(["git", "init", "-b", "main", str(gh_repo)])
    (gh_repo / "README.md").write_text("# BIST Trend Forecaster\nHello!\n", encoding="utf-8")
    (gh_repo / "app.py").write_text("print('ok')\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(gh_repo), "add", "."])
    subprocess.check_call(["git", "-C", str(gh_repo), "commit", "-m", "github main"], env=env)
    subprocess.check_call(["git", "-C", str(gh_repo), "remote", "add", "space", str(space_bare)])

    # space_head yerel depoda olmadığından emin ol
    space_head = (
        subprocess.check_output(
            ["git", "-C", str(gh_repo), "ls-remote", "space", "refs/heads/main"]
        )
        .decode()
        .split()[0]
    )
    pre_check = subprocess.run(
        ["git", "-C", str(gh_repo), "cat-file", "-e", f"{space_head}^{{commit}}"],
        check=False,
    )
    assert pre_check.returncode != 0

    # 3) sync_hf.sync() çalıştır (HF_TOKEN boş -> 'space' remote kullanır)
    monkeypatch.chdir(gh_repo)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    sync_hf.sync(source_ref="main")

    # 4) Space bare reposunda README.md frontmatter + güncel gövde ile push edilmiş olmalı
    pushed_readme = subprocess.check_output(
        ["git", "-C", str(space_bare), "show", "refs/heads/main:README.md"]
    ).decode("utf-8")
    assert "sdk_version: 1.52.1" in pushed_readme
    assert "# BIST Trend Forecaster" in pushed_readme
    pushed_app = subprocess.check_output(
        ["git", "-C", str(space_bare), "show", "refs/heads/main:app.py"]
    ).decode("utf-8")
    assert "print('ok')" in pushed_app


def test_sync_hf_falls_back_to_force_push_when_fetch_fails(tmp_path, monkeypatch):
    """HF Space fetch negotiation hatası verse bile kök ayna (--force) ile senkronize etmeli."""
    env = {
        "GIT_AUTHOR_NAME": "Test Bot",
        "GIT_AUTHOR_EMAIL": "bot@example.com",
        "GIT_COMMITTER_NAME": "Test Bot",
        "GIT_COMMITTER_EMAIL": "bot@example.com",
    }

    space_bare = tmp_path / "space.git"
    subprocess.check_call(["git", "init", "--bare", "-b", "main", str(space_bare)])

    space_seed = tmp_path / "space_seed"
    subprocess.check_call(["git", "clone", str(space_bare), str(space_seed)])
    (space_seed / "README.md").write_text("---\ntitle: Old\n---\n\nOld\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(space_seed), "add", "README.md"])
    subprocess.check_call(
        ["git", "-C", str(space_seed), "commit", "-m", "initial space"],
        env=env,
    )
    subprocess.check_call(["git", "-C", str(space_seed), "push", "origin", "main"])

    gh_repo = tmp_path / "gh_repo"
    subprocess.check_call(["git", "init", "-b", "main", str(gh_repo)])
    (gh_repo / "README.md").write_text("# Fresh Mirror\n", encoding="utf-8")
    (gh_repo / "app.py").write_text("print('fallback ok')\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(gh_repo), "add", "."])
    subprocess.check_call(["git", "-C", str(gh_repo), "commit", "-m", "github main"], env=env)
    subprocess.check_call(["git", "-C", str(gh_repo), "remote", "add", "space", str(space_bare)])

    monkeypatch.chdir(gh_repo)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sync_hf, "_ensure_commit_present", lambda *a, **kw: False)

    sync_hf.sync(source_ref="main")

    pushed_app = subprocess.check_output(
        ["git", "-C", str(space_bare), "show", "refs/heads/main:app.py"]
    ).decode("utf-8")
    assert "fallback ok" in pushed_app
