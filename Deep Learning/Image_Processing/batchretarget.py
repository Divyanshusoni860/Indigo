
from pathlib import Path
import subprocess
import sys

# Paths
project_dir = Path(r"D:\Indigo\Deep Learning\Image_Processing")
input_dir = Path(r"D:\Downloads\Photos\Landscapes")
output_dir = input_dir / "Output"

# Create output directory
output_dir.mkdir(exist_ok=True)

# Supported image formats
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    p for p in input_dir.iterdir()
    if p.is_file() and p.suffix.lower() in extensions
]

if not images:
    print("No images found!")
    sys.exit(1)

for image in images:
    output_file = output_dir / f"{image.stem}_retargeted.jpg"

    command = [
        sys.executable,
        str(project_dir / "deepir2.py"),
        str(image),
        "--device", "cuda",
        "--ratio", "0.60",
        "--max-size", "600",
        "-o", str(output_file)
    ]

    print(f"\nProcessing: {image.name}")

    result = subprocess.run(command)

    if result.returncode == 0:
        print(f"Saved: {output_file}")
    else:
        print(f"Failed: {image.name}")

print("\nBatch processing completed!")
