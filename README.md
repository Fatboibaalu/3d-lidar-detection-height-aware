# 3D Object Detection from LiDAR Data Using Deep Learning

BEng Dissertation — Newcastle University 2025

## Overview
This project introduces a height-aware feature encoding modification for 3D LiDAR object detection. Three features (z_range, z_variance, n_points) are added to both PillarVFE and MeanVFE to preserve vertical information lost during feature compression.

## Hardware
- NVIDIA RTX 4070 (8GB VRAM)
- Intel i7 13th Gen, 32GB RAM
- WSL Ubuntu

## Framework
Built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)

## Modified Files
- `mean_vfe.py` — MeanVFE with height-aware features (used in CenterPoint + Height)
- `pillar_vfe.py` — PillarVFE with height-aware features (used in Hybrid V2)

## Config Files
- `centerpoint_height.yaml` — CenterPoint + Height (KITTI)
- `centerpoint_gt.yaml` — Standard CenterPoint (KITTI)
- `pointpillar_gt.yaml` — Standard PointPillars (KITTI)
- `pointpillar_centerhead.yaml` — Hybrid V1 (KITTI)
- `pointpillar_centerhead_v2.yaml` — Hybrid V2 (KITTI)

## Key Results (BEV AP R40, Moderate)
| Model | Car | Pedestrian | Cyclist |
|-------|-----|------------|---------|
| CenterPoint | 83.22 | 56.42 | 63.92 |
| CP + Height | 83.84 | 57.28 | 65.87 |
| Hybrid V1 | 82.36 | 37.69 | 22.12 |
| Hybrid V2 | 83.59 | 46.73 | 54.67 |

## Author
Baalaji Chandramohan (230202913)
