"""Start evaluation using the project's Windows CPU site-packages, also in spawn children."""
import sys
import site
from pathlib import Path

sys.path.insert(0,str(Path.cwd()))
if Path(".venv-cpu/Lib/site-packages").exists():
    site.addsitedir(".venv-cpu/Lib/site-packages")

if __name__=="__main__":
    from quadworld.infer05e4 import run
    run(sys.argv[1],int(sys.argv[2]))
