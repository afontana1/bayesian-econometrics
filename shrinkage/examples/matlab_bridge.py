from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from shrinkage import MatlabScript, available_scripts


print("Available preserved MATLAB workflows:")
for key, path in available_scripts().items():
    print(key, "->", path)

script = MatlabScript("tvp_shrinkage_lasso")
print("Preserved script path:", script.path)
