# Series X, the title's own dynamic resolution between 1080p and 1440p (output 1440p, then the title's own upscaler).
# About 13% shorter frames than play-X-1440p.ps1 on an RTX 4060 Ti (57.0 and 59.6 ms against 66.0 and 67.9).
#   scripts\play-X-1080-1440p.ps1 -Exe <path of your own copy's executable> [other play-nvidia.ps1 switches]
# Bind the switch here so an explicit false value stays with its name.
param([switch]$MotionBlur)
& "$PSScriptRoot\play-nvidia.ps1" -SeriesX -Lowest 1080 @PSBoundParameters @args
