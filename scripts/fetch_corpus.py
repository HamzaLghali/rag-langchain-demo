"""Récupère la doc Python de LangChain (licence MIT) dans data/raw/.

Usage : python scripts/fetch_corpus.py
- clone « sparse » du dépôt langchain-ai/docs (seulement src/oss/langchain)
- garde ~50 pages utiles (on retire frontend, erreurs, changelog)
- supprime les blocs JavaScript (:::js ... :::) pour ne garder que Python
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/langchain-ai/docs.git"
SUBDIR = "src/oss/langchain"
SKIP = re.compile(r"frontend/|errors/|changelog|academy|get-help")
OUT = Path("data/raw")


def clean(text: str) -> str:
    text = re.sub(r"^[ \t]*:::js\n.*?^[ \t]*:::\n", "", text, flags=re.S | re.M)  # blocs JS
    text = re.sub(r"^[ \t]*:::python\n(.*?)^[ \t]*:::\n", r"\1", text, flags=re.S | re.M)  # garde Python
    return text


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    run = lambda *a: subprocess.run(a, check=True, cwd=tmp)
    run("git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, "docs")
    tmp = tmp / "docs"
    run("git", "sparse-checkout", "set", SUBDIR)

    OUT.mkdir(parents=True, exist_ok=True)
    base = tmp / SUBDIR
    n = 0
    for f in sorted(base.rglob("*.mdx")):
        rel = f.relative_to(base).as_posix()
        if SKIP.search(rel):
            continue
        name = rel.replace("/", "__").removesuffix(".mdx") + ".md"
        url = "https://docs.langchain.com/oss/python/langchain/" + rel.removesuffix(".mdx")
        body = clean(f.read_text(encoding="utf-8"))
        (OUT / name).write_text(body + f"\n\nSource : {url} (LangChain docs, MIT)\n", encoding="utf-8")
        n += 1
    shutil.rmtree(tmp.parent, ignore_errors=True)
    print(f"{n} pages écrites dans {OUT}/")


if __name__ == "__main__":
    main()
