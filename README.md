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

## KITTI Results (BEV AP R40)

### Car
| Model | Easy | Moderate | Hard |
|-------|------|----------|------|
| PointPillars | 90.21 | 84.02 | 81.44 |
| SECOND | 92.14 | 83.47 | 80.94 |
| CenterPoint | 86.16 | 83.22 | 82.89 |
| CP + Height | 88.63 | 83.84 | 83.32 |
| Hybrid V1 | 89.47 | 82.36 | 80.60 |
| Hybrid V2 | 87.97 | 83.59 | 82.32 |

### Pedestrian
| Model | Easy | Moderate | Hard |
|-------|------|----------|------|
| PointPillars | 58.20 | 51.28 | 47.51 |
| SECOND | 59.87 | 54.34 | 50.38 |
| CenterPoint | 59.93 | 56.42 | 52.43 |
| CP + Height | 60.83 | 57.28 | 53.14 |
| Hybrid V1 | 44.52 | 37.69 | 35.12 |
| Hybrid V2 | 52.18 | 46.73 | 43.27 |

### Cyclist
| Model | Easy | Moderate | Hard |
|-------|------|----------|------|
| PointPillars | 74.98 | 60.75 | 56.90 |
| SECOND | 58.70 | 39.17 | 37.07 |
| CenterPoint | 76.49 | 63.92 | 61.03 |
| CP + Height | 77.37 | 65.87 | 62.13 |
| Hybrid V1 | 26.45 | 22.12 | 20.89 |
| Hybrid V2 | 58.93 | 54.67 | 51.34 |

## nuScenes Results (85-scene US subset, 20 epochs)

| Class | PointPillars | SECOND | CenterPoint | CP + Height |
|-------|-------------|--------|-------------|-------------|
| Car | 0.651 | 0.679 | 0.732 | 0.720 |
| Pedestrian | 0.593 | 0.628 | 0.661 | 0.636 |
| Truck | 0.272 | 0.342 | 0.338 | 0.314 |
| Bus | 0.559 | 0.466 | 0.509 | 0.465 |
| Construction Veh. | 0.271 | 0.076 | 0.063 | 0.140 |
| Barrier | 0.216 | 0.280 | 0.299 | 0.340 |
| Motorcycle | 0.007 | 0.083 | 0.109 | 0.159 |
| Bicycle | 0.021 | 0.031 | 0.127 | 0.089 |
| Traffic Cone | 0.304 | 0.468 | 0.442 | 0.460 |
| Trailer | 0.000 | 0.019 | 0.142 | 0.000 |
| **mAP** | **0.289** | **0.307** | **0.342** | **0.332** |
| **NDS** | **0.399** | **0.414** | **0.469** | **0.409** |

## Author
Baalaji Chandramohan (230202913)

Supervised by Dr Shidong Wang and Dr Mohsen Naqvi
