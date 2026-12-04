# Checkpoints

`resnet50_cam2_lambda0.5.pth` is the project's selected ROI-guided ResNet-50 (λ = 0.5, threshold 0.29).
`make export-model` turns it into a served model version; `make verify-checkpoint` checks its SHA-256.

The file is 94 MB. `.gitattributes` routes `checkpoints/*.pth` through Git LFS: run `git lfs install` before
committing a new checkpoint, or attach checkpoints to a GitHub Release and download them here instead.
