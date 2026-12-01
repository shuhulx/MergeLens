import shutil
from pathlib import Path

from mergelens.bundle import verify_bundle


def test_cross_package_bundle_and_modified_artifact(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "examples" / "bundle"
    copy = tmp_path / "bundle"
    shutil.copytree(folder, copy)
    pin = "d8457267b5e7f226c5cf2e5f57c3d0117064487b9757d90800ca3aa0c080ce11"
    assert verify_bundle(copy / "manifest.json", pin)["status"] == "verified"
    file = copy / "weights.json"
    file.write_bytes(file.read_bytes() + b" ")
    assert verify_bundle(copy / "manifest.json", pin)["status"] == "invalid"
    file.unlink()
    assert verify_bundle(copy / "manifest.json", pin)["status"] == "invalid"
