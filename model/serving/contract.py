"""The mammo_reader contract shared by Triton and the dev server (KServe v2 protocol)."""

READER = "mammo_reader"
NETWORK = "resnet_cam2"
INPUTS = ("IMAGE", "MODEL_VERSION")
PNG_OUTPUTS = {
    "ORIGINAL_PNG": "original",
    "PROCESSED_PNG": "processed",
    "BENIGN_CAM_PNG": "benign_cam",
    "MALIGNANT_CAM_PNG": "malignant_cam",
}
OUTPUTS = ("SCORES", "META", *PNG_OUTPUTS)
UNSUPPORTED = "UNSUPPORTED_IMAGE:"
UNKNOWN_VERSION = "UNKNOWN_VERSION:"
