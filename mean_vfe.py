import torch
from .vfe_template import VFETemplate


class MeanVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.use_height_features = model_cfg.get('USE_HEIGHT_FEATURES', False)
        if self.use_height_features:
            self.num_point_features = num_point_features + 3
        else:
            self.num_point_features = num_point_features

    def get_output_feature_dim(self):
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        voxel_features, voxel_num_points = batch_dict['voxels'], batch_dict['voxel_num_points']

        # Original mean features
        points_mean = voxel_features[:, :, :].sum(dim=1, keepdim=False)
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        points_mean = points_mean / normalizer

        if self.use_height_features:
            # Height-aware features
            mask = torch.arange(voxel_features.shape[1], device=voxel_features.device).unsqueeze(0) < voxel_num_points.unsqueeze(1)
            z_vals = voxel_features[:, :, 2]

            # z_range: height spread in this voxel
            z_masked_max = z_vals.clone()
            z_masked_max[~mask] = -1000
            z_max = z_masked_max.max(dim=1)[0]

            z_masked_min = z_vals.clone()
            z_masked_min[~mask] = 1000
            z_min = z_masked_min.min(dim=1)[0]

            f_z_range = (z_max - z_min)

            # num_points: normalized point count
            f_npoints = voxel_num_points.float() / 5.0

            # z_variance: vertical spread
            z_mean = (z_vals * mask.float()).sum(dim=1) / torch.clamp_min(voxel_num_points.float(), min=1.0)
            f_z_var = (((z_vals - z_mean.unsqueeze(1)) ** 2) * mask.float()).sum(dim=1) / torch.clamp_min(voxel_num_points.float(), min=1.0)

            # Concatenate: [mean_features, z_range, npoints, z_var]
            height_features = torch.stack([f_z_range, f_npoints, f_z_var], dim=1)
            points_mean = torch.cat([points_mean, height_features], dim=1)

        batch_dict['voxel_features'] = points_mean.contiguous()
        return batch_dict
