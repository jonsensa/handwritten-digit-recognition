import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(cmd):
    print("\n=== Running:", " ".join(cmd), "===\n")
    subprocess.run(cmd, check=True)

def main():
    # 1) Train digits (your existing script)
    run([sys.executable, str(ROOT / "main.py")])

    # 2) Train letters
    run([sys.executable, str(ROOT / "training" / "train_letters_cnn.py")])
    run([sys.executable, str(ROOT / "training" / "train_letters_logreg.py")])

    print("\n✅ All models trained. You can now run:")
    print("   streamlit run app.py\n")

if __name__ == "__main__":
    main()
