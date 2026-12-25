"""Metadata-only observations of the official December 2026 preview release."""

REPOSITORY = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
PARAMS = "params.json"
INDEX = "consolidated.safetensors.index.json"
PARAMS_SHA256 = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"
INDEX_SHA256 = "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c"
PAYLOAD_BYTES = 63_283_851_710
HIDDEN_WIDTH, SUBLAYERS, CLAMP = 3072, 72, 16.0
PHYSICAL_LAYER_IDS = (
    5,
    7,
    9,
    12,
    14,
    16,
    18,
    21,
    23,
    25,
    27,
    30,
    32,
    34,
    36,
    39,
    41,
    43,
    45,
    48,
    50,
    52,
    54,
    57,
    59,
    61,
    64,
    66,
)
# (complete file size, HF LFS SHA256, JSON-header SHA256). Header data was
# observed using strict HTTP ranges ending before the first tensor byte.
SHARDS = {
    "consolidated-00001-of-00004.safetensors": (
        19_998_636_842,
        "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
        "294835d52c07ff0d6f98b59b47ed1b9a83899048ca2800d9830600a9b5b5b59c",
    ),
    "consolidated-00002-of-00004.safetensors": (
        19_978_548_978,
        "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
        "edb63be07468271b18bb98690ad589c74384faf588eaad40767ca3eea9059b8e",
    ),
    "consolidated-00003-of-00004.safetensors": (
        19_998_712_196,
        "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
        "14e096243cf97296b75c08a84d4ebfdd1bb084d8282d7a1ee3b679182a3abdd6",
    ),
    "consolidated-00004-of-00004.safetensors": (
        3_314_684_526,
        "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
        "4a2243e470db928bec741fd5b3a4eb62a53a5416ecf1a7b762ea4e0e2c75abd7",
    ),
}
