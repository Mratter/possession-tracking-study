"""Compile the private LaTeX source in the same Modal workspace as the experiments."""
import hashlib
import json
from pathlib import Path
import modal

app=modal.App("interp-private-typeset")
image=modal.Image.debian_slim(python_version="3.11")


@app.function(image=image,cpu=(0.25,1),memory=(512,2048),max_containers=1,retries=0,
              timeout=480,startup_timeout=120,scaledown_window=2)
def compile_pdf(sources):
    import os
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        env=dict(os.environ,DEBIAN_FRONTEND="noninteractive",SOURCE_DATE_EPOCH="1795737600")
        subprocess.run(["apt-get","-qq","update"],check=True,env=env,timeout=120)
        subprocess.run(["apt-get","-qq","install","--no-install-recommends","-y","texlive-latex-recommended","cm-super-minimal","poppler-utils"],
                       check=True,env=env,timeout=220,stdout=subprocess.DEVNULL)
        for name,content in sources.items():
            (root/name).write_bytes(content)
        for _ in range(2):
            p=subprocess.run(["pdflatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","main.tex"],
                             cwd=root,env=env,capture_output=True,timeout=45)
            if p.returncode:
                raise ValueError(p.stdout.decode(errors="replace")[-2200:])
        log=(root/"main.log").read_text(errors="replace")
        assert "undefined references" not in log and "LaTeX Warning: Citation" not in log
        subprocess.run(["pdftoppm","-scale-to","800","-png","main.pdf","page"],cwd=root,check=True,timeout=30)
        previews={p.name:p.read_bytes() for p in sorted(root.glob("page-*.png"))}
        return (root/"main.pdf").read_bytes(),previews,[line for line in log.splitlines() if
                line.startswith(("This is pdfTeX","Output written","Overfull","LaTeX Warning"))]


@app.local_entrypoint()
def main():
    folder=Path("paper")
    sources={p.name:p.read_bytes() for p in folder.glob("*.tex")}
    pdf,previews,lines=compile_pdf.remote(sources)
    for name,content in previews.items():
        (Path("work")/name).write_bytes(content)
    (folder/"main.pdf").write_bytes(pdf)
    Path("results/modern/compile.json").write_text(json.dumps(dict(
        source_sha256={k:hashlib.sha256(v).hexdigest() for k,v in sources.items()},
        pdf_sha256=hashlib.sha256(pdf).hexdigest(),log=lines),indent=2)+"\n")

