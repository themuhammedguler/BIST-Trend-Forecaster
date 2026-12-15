"""Hugging Face Spaces Senkronizasyon Betiği.

GitHub `README.md` dosyasını temiz tutar (frontmatter tablosu olmadan),
Hugging Face Spaces'e push ederken ise gerekli YAML frontmatter bloğunu
otomatik ekleyerek Spaces uygulamasının kesintisiz çalışmasını sağlar.
"""

import os
import subprocess
import sys


def sync():
    try:
        hf_token = os.getenv("HF_TOKEN", "").strip()
        target_remote = (
            f"https://themuhammedguler:{hf_token}@huggingface.co/spaces/"
            "themuhammedguler/BIST-Trend-Forecaster"
            if hf_token
            else "space"
        )
        source_ref = "HEAD" if hf_token else "main"
        tree_sha = (
            subprocess.check_output(["git", "rev-parse", f"{source_ref}^{{tree}}"]).decode().strip()
        )
        readme_content = subprocess.check_output(["git", "show", f"{source_ref}:README.md"]).decode(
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

        space_head = (
            subprocess.check_output(["git", "ls-remote", target_remote, "refs/heads/main"])
            .decode()
            .split()[0]
        )

        commit_sha = (
            subprocess.check_output(
                [
                    "git",
                    "commit-tree",
                    new_tree_sha,
                    "-p",
                    space_head,
                    "-m",
                    "deploy: sync main with HF space frontmatter",
                ]
            )
            .decode()
            .strip()
        )

        subprocess.check_call(["git", "push", target_remote, f"{commit_sha}:refs/heads/main"])
        print("Hugging Face Spaces ile basariyla senkronize edildi!")
    except Exception as e:
        print(f"Hata olustu: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    sync()
