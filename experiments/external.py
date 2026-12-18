"""Reproduce the public glucose comparisons without HPP inputs."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from experiments import cgmacros, glucose
from experiments.meal_data import BUT_RELEASE, but_manifest
from loaders import ROOT, fetch

BUT_MANIFEST = "e340391f80a2aa336e4d3b242eae14a997aed7b914ff35e104b16283a79a86c1"
CGMACROS = "https://physionet.org/files/cgmacros/1.0.0/CGMacros_dateshifted365.zip"


def but_cgm(output):
    directory = output / "but-cgm"
    manifest = directory / "SHA256SUMS.txt"
    fetch(BUT_RELEASE + manifest.name, manifest, BUT_MANIFEST)

    def download(item):
        name, checksum = item
        fetch(BUT_RELEASE + name, directory / name, checksum)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, but_manifest(manifest).items()))
    args = SimpleNamespace(dataset="but", but_root=directory, base_work=ROOT / "hpp",
                           eligibility_receipt=output / "but_preflight.json",
                           phase="preflight", device="cpu", draws=4000)
    args.eligibility_receipt.write_text(json.dumps(glucose.assess(args), allow_nan=False))
    args.phase = "score"
    return glucose.assess(args)


def main():
    output = Path("output")
    output.mkdir(exist_ok=True)
    print("BUT CGM")
    but = but_cgm(output)
    if but["status"] != "scored":
        raise ValueError("Incomplete BUT CGM comparison")
    (output / "but.json").write_text(json.dumps(but, indent=2, allow_nan=False))

    print("CGMacros")
    archive = output / "cgmacros.zip"
    fetch(CGMACROS, archive, cgmacros.PUBLISHED_ZIP)
    macros = cgmacros.evaluate(archive)
    if macros["status"] != "scored":
        raise ValueError("Incomplete CGMacros comparison")
    (output / "cgmacros.json").write_text(json.dumps(macros, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
