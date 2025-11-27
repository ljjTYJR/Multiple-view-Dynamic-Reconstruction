"""Wide-baseline matching using UFM models."""

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from submodules.ufm.uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement, UniFlowMatchConfidence


class WideBaselineMatcher:
    def __init__(self, model_type="base", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls = UniFlowMatchClassificationRefinement if model_type == "refine" else UniFlowMatchConfidence
        name = "infinity1096/UFM-Refine" if model_type == "refine" else "infinity1096/UFM-Base"
        self.model = cls.from_pretrained(name).to(self.device).eval()

    def load_image(self, path):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to load: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def predict(self, src, tgt):
        """Predict flow(B,2,H,W) and cov(B,H,W)."""
        if isinstance(src, np.ndarray):
            src = torch.from_numpy(src).to(self.device)
        if isinstance(tgt, np.ndarray):
            tgt = torch.from_numpy(tgt).to(self.device)
        with torch.no_grad():
            res = self.model.predict_correspondences_batched(source_image=src, target_image=tgt)
        return res.flow.flow_output, res.covisibility.mask

    def downsample_flow(self, flow, cov, scale):
        """Downsample flow and covisibility by scale factor using interpolation.
        Args:
            flow: (B,2,H,W) flow field
            cov: (B,H,W) covisibility mask
            scale: downsampling factor (e.g., 2 means half resolution)
        Returns:
            flow_down: (B,2,H/scale,W/scale) downsampled flow (scaled accordingly)
            cov_down: (B,H/scale,W/scale) downsampled covisibility (bilinear interp)
        """
        import torch.nn.functional as F

        if scale == 1:
            return flow, cov

        _, _, H, W = flow.shape
        H_new, W_new = H // scale, W // scale

        # Downsample flow using bilinear interpolation and scale the values
        flow_down = F.interpolate(flow, size=(H_new, W_new), mode='bilinear', align_corners=False) / scale

        # Downsample covisibility using bilinear interpolation (smoother than max pooling)
        cov_down = F.interpolate(cov.unsqueeze(1), size=(H_new, W_new), mode='bilinear', align_corners=False).squeeze(1)

        return flow_down, cov_down

    def extract_matches(self, flow, cov, threshold=0.5, step=None):
        """Extract src_pts(N,2), tgt_pts(N,2), conf(N) from flow(B,2,H,W), cov(B,H,W)."""
        if isinstance(flow, np.ndarray):
            flow = torch.from_numpy(flow).to(self.device)
        if isinstance(cov, np.ndarray):
            cov = torch.from_numpy(cov).to(self.device)
        if flow.ndim == 3:
            flow, cov = flow.unsqueeze(0), cov.unsqueeze(0)

        B, _, H, W = flow.shape
        flow = flow.permute(0, 2, 3, 1)  # (B,2,H,W) -> (B,H,W,2)

        # Generate sampling grid or mask
        if step is None:
            # Dense: vectorized mask across all batches
            mask = cov > threshold  # (B,H,W)
            batch_idx, y, x = torch.where(mask)
        else:
            # Sparse grid: create grid once, broadcast to all batches
            y_grid, x_grid = torch.meshgrid(torch.arange(0, H, step, device=self.device),
                                            torch.arange(0, W, step, device=self.device), indexing='ij')
            # Expand to batch: (H',W') -> (B,H',W')
            y_grid = y_grid.unsqueeze(0).expand(B, -1, -1)
            x_grid = x_grid.unsqueeze(0).expand(B, -1, -1)
            cov_sampled = cov[:, y_grid[0], x_grid[0]]  # (B,H',W')
            mask = cov_sampled > threshold
            batch_idx, y_idx, x_idx = torch.where(mask)
            y = y_grid[batch_idx, y_idx, x_idx]
            x = x_grid[batch_idx, y_idx, x_idx]

        if len(x) == 0:
            return torch.empty(0, 2, device=self.device), torch.empty(0, 2, device=self.device), \
                   torch.empty(0, device=self.device)

        # Extract flow and confidence using advanced indexing
        x_f, y_f = x.float(), y.float()
        flow_vals = flow[batch_idx, y, x]  # (N,2)
        conf = cov[batch_idx, y, x]        # (N,)

        src_pts = torch.stack([x_f, y_f], dim=1)
        tgt_pts = torch.stack([x_f + flow_vals[:, 0], y_f + flow_vals[:, 1]], dim=1)

        return src_pts, tgt_pts, conf

    def match(self, src, tgt, threshold=0.5, step=None, dense=False):
        """Full pipeline: src/tgt -> {src_points, tgt_points, confidences, num_matches}."""
        if isinstance(src, str):
            src = self.load_image(src)
        if isinstance(tgt, str):
            tgt = self.load_image(tgt)
        flow, cov = self.predict(src, tgt)
        src_pts, tgt_pts, conf = self.extract_matches(flow, cov, threshold, step)
        out = {'src_points': src_pts, 'tgt_points': tgt_pts, 'confidences': conf, 'num_matches': len(src_pts)}
        if dense:
            out.update({'flow': flow, 'covisibility': cov})
        return out

    def visualize_flow(self, src_imgs, tgt_imgs, flow, cov, threshold=0.5, max_matches=100, save_path=None):
        """Debug visualization: show flow as correspondences for first batch pair.
        Args:
            src_imgs: (B,H,W,3) RGB or (B,3,H,W) BGR tensor/array
            tgt_imgs: (B,H,W,3) RGB or (B,3,H,W) BGR tensor/array
            flow: (B,2,H,W) flow field
            cov: (B,H,W) covisibility mask
            threshold: confidence threshold for valid matches
            max_matches: max number of matches to visualize (for clarity)
            save_path: optional path to save visualization
        """
        # Convert to numpy and handle different formats
        if isinstance(src_imgs, torch.Tensor):
            src_imgs = src_imgs.cpu().numpy()
        if isinstance(tgt_imgs, torch.Tensor):
            tgt_imgs = tgt_imgs.cpu().numpy()
        if isinstance(flow, torch.Tensor):
            flow = flow.cpu().numpy()
        if isinstance(cov, torch.Tensor):
            cov = cov.cpu().numpy()

        # Take first pair from batch
        src_img = src_imgs[0]  # (H,W,3) or (3,H,W)
        tgt_img = tgt_imgs[0]
        flow_0 = flow[0]       # (2,H,W)
        cov_0 = cov[0]         # (H,W)

        # Handle (3,H,W) -> (H,W,3) conversion and BGR->RGB
        if src_img.shape[0] == 3:
            src_img = src_img.transpose(1, 2, 0)[:, :, ::-1]  # BGR->RGB
        if tgt_img.shape[0] == 3:
            tgt_img = tgt_img.transpose(1, 2, 0)[:, :, ::-1]

        # Normalize to [0, 1] if needed
        if src_img.max() > 1:
            src_img = src_img.astype(np.float32) / 255.0
        if tgt_img.max() > 1:
            tgt_img = tgt_img.astype(np.float32) / 255.0

        # Extract matches with sparse sampling for visualization
        H, W = cov_0.shape
        step = max(H // 30, W // 30, 10)  # Sparse grid for clean visualization
        y_grid, x_grid = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing='ij')
        mask = cov_0[y_grid, x_grid] > threshold
        y, x = y_grid[mask].flatten(), x_grid[mask].flatten()

        if len(x) == 0:
            print("Warning: No matches found above threshold")
            return

        # Convert flow to target points
        flow_hw = flow_0.transpose(1, 2, 0)  # (2,H,W) -> (H,W,2)
        tgt_x = x + flow_hw[y, x, 0]
        tgt_y = y + flow_hw[y, x, 1]
        conf = cov_0[y, x]

        # Subsample for clarity
        if len(x) > max_matches:
            indices = np.linspace(0, len(x) - 1, max_matches, dtype=int)
            x, y, tgt_x, tgt_y, conf = x[indices], y[indices], tgt_x[indices], tgt_y[indices], conf[indices]

        # Create visualization
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        h_src, w_src = src_img.shape[:2]
        combined = np.concatenate([src_img, tgt_img], axis=1)
        ax.imshow(combined)

        # Draw correspondences
        for i in range(len(x)):
            color = plt.cm.viridis(conf[i])
            ax.plot([x[i], tgt_x[i] + w_src], [y[i], tgt_y[i]], 'o-', color=color,
                   linewidth=1.5, markersize=4, alpha=0.7)

        ax.set_title(f"Flow Correspondences (First Pair) - {len(x)} matches")
        ax.axis('off')

        # Add colorbar for confidence
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=threshold, vmax=1.0))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label='Covisibility Confidence', shrink=0.6)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.tight_layout()
            plt.show()

        plt.close()