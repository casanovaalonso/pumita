"""Versioned official artifacts and measured runtime requirements, without downloads."""

VERSION = 1
MODEL, CONTROL, FREQUENCY, D275 = "model", "control", "frequency", "d275"
SDK_DLLS = {
    "amdhip64_7.dll": "ae72615dfaa133f71210e3c46eb6414818413445cb91a58c17f9d125059adb40",
    "libhipblaslt.dll": "5230784003cb8083dc786c74a31e02ba8c9ec4204c31b8c62a44cd5f800ceeca",
    "amd_comgr0702.dll": "2ff49a5f98fd994038df49ca8887167d3fb7297e0d44b07db845f527588fe3e1",
}
PROFILES = {
    CONTROL: "ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b",
    FREQUENCY: "cf3d8f1ef47fa05a28e37450821ef5f10a17850f20a7f3472c9611fdd16aba9a",
}
OFFICIAL = {
    "2.25": dict(name="qwen4:2.25", mode="uniform", bytes=25322475195,
                 sha256="26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3",
                 revision="44417fb084ab5f0c48e40c7c23231a4e2ea079b8", codecs=("h64",)),
    "2.75": dict(name="qwen4:2.75", mode="d275", bytes=27337869216,
                 sha256="e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23",
                 revision="9e708489955a6a05e8de3a15028e3c99ff9ecf8a", codecs=("h64", "q4")),
}
# Compatibility view used by existing callers; hashes have a single definition above.
PACKS = {key: (value["mode"], value["bytes"], value["sha256"], value["revision"])
         for key, value in OFFICIAL.items()}
DIGESTS = {MODEL: OFFICIAL["2.25"]["sha256"], D275: OFFICIAL["2.75"]["sha256"], **PROFILES}
MODEL_SIZE, D275_SIZE = OFFICIAL["2.25"]["bytes"], OFFICIAL["2.75"]["bytes"]
ALIASES = {value["name"]: key for key, value in OFFICIAL.items()}
CHOICES = (*PACKS, *ALIASES, "local")
ENGINE_REQUIREMENTS = dict(platform="windows-x64", backend="HIP", sdk="7.2.1",
                           architecture="gfx1201", device="RX 9070 XT", model="qwen4exp")


def normalize(name):
    if not isinstance(name, str):
        raise ValueError("Expected a model name string")
    key = ALIASES.get(name, name)
    if key not in (*PACKS, "local"):
        raise ValueError(f"Unknown model {name!r}; choose {', '.join(CHOICES)}")
    return key


def filename(name):
    return f"Qwen4-35B-A3B-Pumita-{normalize(name)}bpw.basalt"


def download_identity(name):
    key = normalize(name)
    _, size, sha, revision = PACKS[key]
    file = filename(key)
    repository = "casanovalonso/" + file.removesuffix(".basalt")
    return dict(catalog_version=VERSION, model=OFFICIAL[key]["name"], bytes=size, sha256=sha,
                revision=revision, url=f"https://huggingface.co/{repository}/resolve/{revision}/{file}")
