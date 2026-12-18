"""Hugging Face Spaces Senkronizasyon Betiği.

GitHub `README.md` dosyasını temiz tutar (frontmatter tablosu olmadan),
Hugging Face Spaces'e push ederken ise gerekli YAML frontmatter bloğunu
otomatik ekleyerek Spaces uygulamasının kesintisiz çalışmasını sağlar.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _redact(text: str, secret: str) -> str:
    """Hata çıktılarında HF_TOKEN gibi gizli anahtarları maskeler."""
    return text.replace(secret, "***") if secret else text


def _ensure_commit_present(commit_sha: str, remote: str, secret: str) -> bool:
    """Hedef Space HEAD commit nesnesi yerel .git veritabanında yoksa indirir.

    Ubuntu 26.04 / Git 2.56+ runner'larında Git wire protocol v2, ilişkisiz geçmişe
    sahip Hugging Face Space deposundan `--depth=1` fetch ederken
    `fatal: expected 'acknowledgments'` hatası verebilir. Bu nedenle önce klasik
    `protocol.version=0` ile sığ fetch, ardından tam fetch denenir; tüm fetch
    denemeleri başarısız olursa False döndürülerek kök ayna commit (--force)
    ile güvenli senkronizasyona geçilir.
    """
    check = subprocess.run(
        ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if check.returncode == 0:
        return True

    attempts = (
        [
            "git",
            "-c",
            "protocol.version=0",
            "fetch",
            "--no-tags",
            "--depth=1",
            remote,
            "refs/heads/main",
        ],
        [
            "git",
            "-c",
            "protocol.version=0",
            "fetch",
            "--no-tags",
            remote,
            "refs/heads/main",
        ],
        ["git", "fetch", "--no-tags", remote, "refs/heads/main"],
    )
    last_err = ""
    for cmd in attempts:
        fetch = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if fetch.returncode == 0:
            recheck = subprocess.run(
                ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if recheck.returncode == 0:
                return True
        last_err = _redact(fetch.stderr.strip(), secret)

    print(
        f"Uyari: Space HEAD fetch basarisiz ({last_err}); "
        "kok ayna commit (--force) ile devam ediliyor.",
        file=sys.stderr,
    )
    return False


def sync(source_ref: str | None = None) -> None:
    hf_token = os.getenv("HF_TOKEN", "").strip()
    try:
        target_remote = (
            f"https://themuhammedguler:{hf_token}@huggingface.co/spaces/"
            "themuhammedguler/BIST-Trend-Forecaster"
            if hf_token
            else "space"
        )
        ref = source_ref or ("HEAD" if hf_token else "main")
        tree_sha = subprocess.check_output(["git", "rev-parse", f"{ref}^{{tree}}"]).decode().strip()
        readme_content = subprocess.check_output(["git", "show", f"{ref}:README.md"]).decode(
            "utf-8"
        )

        frontmatter = (
            "---\n"
            "title: BIST Trend Forecaster\n"
            "emoji: 📈\n"
            "colorFrom: green\n"
            "colorTo: blue\n"
            "sdk: streamlit\n"
            "sdk_version: 1.52.1\n"
            "python_version: 3.11\n"
            "app_file: app.py\n"
            "pinned: false\n"
            "---\n\n"
        )
        hf_readme = frontmatter + readme_content

        p = subprocess.Popen(
            ["git", "hash-object", "-w", "--stdin"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        blob_sha, _ = p.communicate(input=hf_readme.encode("utf-8"))
        blob_sha = blob_sha.decode().strip()

        ls_tree = subprocess.check_output(["git", "ls-tree", tree_sha]).decode("utf-8")
        new_ls_lines = []
        for line in ls_tree.strip().split("\n"):
            if line.endswith("\tREADME.md"):
                mode = line.split()[0]
                new_ls_lines.append(f"{mode} blob {blob_sha}\tREADME.md")
            else:
                new_ls_lines.append(line)

        new_ls_data = "\n".join(new_ls_lines) + "\n"

        p = subprocess.Popen(["git", "mktree"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        new_tree_sha, _ = p.communicate(input=new_ls_data.encode("utf-8"))
        new_tree_sha = new_tree_sha.decode().strip()

        ls_remote_out = subprocess.check_output(
            ["git", "-c", "protocol.version=0", "ls-remote", target_remote, "refs/heads/main"]
        ).decode()
        if not ls_remote_out.strip():
            raise RuntimeError("HF Space refs/heads/main bulunamadi.")
        space_head = ls_remote_out.split()[0]

        has_parent = _ensure_commit_present(space_head, target_remote, hf_token)

        commit_cmd = ["git", "commit-tree", new_tree_sha]
        if has_parent:
            commit_cmd.extend(["-p", space_head])
        commit_cmd.extend(["-m", "deploy: sync main with HF space frontmatter"])
        commit_sha = subprocess.check_output(commit_cmd).decode().strip()

        push_cmd = ["git", "-c", "protocol.version=0", "push"]
        if not has_parent:
            push_cmd.append("--force")
        push_cmd.extend([target_remote, f"{commit_sha}:refs/heads/main"])
        push = subprocess.run(
            push_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if push.returncode != 0:
            raise RuntimeError(f"HF Space push basarisiz: {_redact(push.stderr.strip(), hf_token)}")

        print("Hugging Face Spaces ile basariyla senkronize edildi!")
    except Exception as e:
        print(f"Hata olustu: {_redact(str(e), hf_token)}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hugging Face Spaces senkronizasyon betigi")
    parser.add_argument(
        "--ref",
        default=None,
        help="Senkronize edilecek git referansi (varsayilan: HF_TOKEN varsa HEAD, yoksa main)",
    )
    args = parser.parse_args()
    sync(source_ref=args.ref)


if __name__ == "__main__":
    main()
