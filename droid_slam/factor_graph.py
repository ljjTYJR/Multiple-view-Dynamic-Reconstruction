import torch
import lietorch
import numpy as np

import matplotlib.pyplot as plt
from lietorch import SE3
from modules.corr import CorrBlock, AltCorrBlock
import geom.projective_ops as pops

from cuda_timer import CudaTimer
from functools import partial

if torch.__version__.startswith("2"):
    autocast = partial(torch.autocast, device_type="cuda")
else:
    autocast = torch.cuda.amp.autocast

from wide_matcher import WideBaselineMatcher


class FactorGraph:
    def __init__(self, video, update_op, device="cuda", corr_impl="volume", max_factors=-1, upsample=False):
        self.video = video
        self.update_op = update_op
        self.device = device
        self.max_factors = max_factors
        self.corr_impl = corr_impl
        self.upsample = upsample

        # operator at 1/8 resolution
        self.ht = ht = video.ht // 8
        self.wd = wd = video.wd // 8

        self.coords0 = pops.coords_grid(ht, wd, device=device)
        self.ii = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj = torch.as_tensor([], dtype=torch.long, device=device)
        self.age = torch.as_tensor([], dtype=torch.long, device=device)

        self.corr, self.net, self.inp = None, None, None
        self.damping = 1e-6 * torch.ones_like(self.video.disps)

        self.target = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

        # inactive factors
        self.ii_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.ii_bad = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_bad = torch.as_tensor([], dtype=torch.long, device=device)

        self.target_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

    def __filter_repeated_edges(self, ii, jj):
        """remove duplicate edges"""
        # filter if (ii, jj) insersect with any active edge
        if len(self.ii) > 0:
            mask = ((ii[:, None] == self.ii) & (jj[:, None] == self.jj)).any(dim=-1)
            ii = ii[~mask]
            jj = jj[~mask]

        # filter if (ii, jj) intersect with any inactive edge
        if len(self.ii_inac) > 0:
            mask = ((ii[:, None] == self.ii_inac) & (jj[:, None] == self.jj_inac)).any(
                dim=-1
            )
            ii = ii[~mask]
            jj = jj[~mask]

        return ii, jj

    def print_edges(self):
        ii = self.ii.cpu().numpy()
        jj = self.jj.cpu().numpy()

        ix = np.argsort(ii)
        ii = ii[ix]
        jj = jj[ix]
        print(f"length of edges: {len(ii)}")

        w = torch.mean(self.weight, dim=[0,2,3,4]).cpu().numpy()
        w = w[ix]
        for e in zip(ii, jj, w):
            print(e)
        print()

    def filter_edges(self):
        """ remove bad edges """
        conf = torch.mean(self.weight, dim=[0,2,3,4])
        mask = (torch.abs(self.ii-self.jj) > 2) & (conf < 0.001)

        self.ii_bad = torch.cat([self.ii_bad, self.ii[mask]])
        self.jj_bad = torch.cat([self.jj_bad, self.jj[mask]])
        self.rm_factors(mask, store=False)

    def clear_edges(self):
        self.rm_factors(self.ii >= 0)
        self.net = None
        self.inp = None

    @autocast(enabled=True)
    def add_factors(self, ii, jj, remove=False):
        """add edges to factor graph"""

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii, dtype=torch.long, device=self.device)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj, dtype=torch.long, device=self.device)

        # remove duplicate edges
        ii, jj = self.__filter_repeated_edges(ii, jj)

        if ii.shape[0] == 0:
            return

        # place limit on number of factors
        if (
            self.max_factors > 0
            and self.ii.shape[0] + ii.shape[0] > self.max_factors
            and self.corr is not None
            and remove
        ):

            ix = torch.arange(len(self.age))[torch.argsort(self.age).cpu()]
            self.rm_factors(ix >= self.max_factors - ii.shape[0], store=True)

        net = self.video.nets[ii].to(self.device).unsqueeze(0)

        # correlation volume for new edges
        if self.corr_impl == "volume":
            c = (ii == jj).long()
            fmap1 = self.video.fmaps[ii, 0].to(self.device).unsqueeze(0)
            fmap2 = self.video.fmaps[jj, c].to(self.device).unsqueeze(0)
            corr = CorrBlock(fmap1, fmap2)
            self.corr = corr if self.corr is None else self.corr.cat(corr)

            inp = self.video.inps[ii].to(self.device).unsqueeze(0)
            self.inp = inp if self.inp is None else torch.cat([self.inp, inp], 1)

        with autocast(enabled=False):
            target, _ = self.video.reproject(ii, jj)
            weight = torch.zeros_like(target)

        self.ii = torch.cat([self.ii, ii], 0)
        self.jj = torch.cat([self.jj, jj], 0)
        self.age = torch.cat([self.age, torch.zeros_like(ii)], 0)

        # reprojection factors
        self.net = net if self.net is None else torch.cat([self.net, net], 1)

        self.target = torch.cat([self.target, target], 1)
        self.weight = torch.cat([self.weight, weight], 1)


    @autocast(enabled=True)
    def rm_factors(self, mask, store=False):
        """ drop edges from factor graph """

        # store estimated factors
        if store:
            self.ii_inac = torch.cat([self.ii_inac, self.ii[mask]], 0)
            self.jj_inac = torch.cat([self.jj_inac, self.jj[mask]], 0)
            self.target_inac = torch.cat([self.target_inac, self.target[:,mask]], 1)
            self.weight_inac = torch.cat([self.weight_inac, self.weight[:,mask]], 1)

        self.ii = self.ii[~mask]
        self.jj = self.jj[~mask]
        self.age = self.age[~mask]

        if self.corr_impl == "volume":
            self.corr = self.corr[~mask]

        if self.net is not None:
            self.net = self.net[:,~mask]

        if self.inp is not None:
            self.inp = self.inp[:,~mask]

        self.target = self.target[:,~mask]
        self.weight = self.weight[:,~mask]


    @autocast(enabled=True)
    def rm_keyframe(self, ix):
        """ drop edges from factor graph """

        t = self.video.counter.value
        # with self.video.get_lock():
        self.video.images[ix : t - 1] = self.video.images[ix + 1 : t].clone()
        self.video.poses[ix : t - 1] = self.video.poses[ix + 1 : t].clone()
        self.video.disps[ix : t - 1] = self.video.disps[ix + 1 : t].clone()
        self.video.disps_sens[ix : t - 1] = self.video.disps_sens[ix + 1 : t].clone()
        self.video.intrinsics[ix : t - 1] = self.video.intrinsics[ix + 1 : t].clone()

        self.video.nets[ix : t - 1] = self.video.nets[ix + 1 : t].clone()
        self.video.inps[ix : t - 1] = self.video.inps[ix + 1 : t].clone()
        self.video.fmaps[ix : t - 1] = self.video.fmaps[ix + 1 : t].clone()
        self.video.tstamp[ix: t - 1] = self.video.tstamp[ix + 1 : t].clone()

        m = (self.ii_inac == ix) | (self.jj_inac == ix)
        self.ii_inac[self.ii_inac >= ix] -= 1
        self.jj_inac[self.jj_inac >= ix] -= 1

        if torch.any(m):
            self.ii_inac = self.ii_inac[~m]
            self.jj_inac = self.jj_inac[~m]
            self.target_inac = self.target_inac[:, ~m]
            self.weight_inac = self.weight_inac[:, ~m]

        m = (self.ii == ix) | (self.jj == ix)

        self.ii[self.ii >= ix] -= 1
        self.jj[self.jj >= ix] -= 1
        self.rm_factors(m, store=False)

    def get_edges(self):
        es = []
        for i, j in zip(self.ii.cpu().numpy(), self.jj.cpu().numpy()):
            es.append((i, j))
        return es, None

    @autocast(enabled=True)
    def update(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, motion_only=False, model_type="droid"):
        """ run update operator on factor graph """

        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        if model_type == "droid":
            self.net, delta, weight, damping, upmask = \
                    self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
        else:
            # meagasam net update, for the megasam net, motion probability is also returned.
            self.net, delta, weight, damping, upmask, mot_prob, refined_w = \
                    (self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj))
            weight = mot_prob

        if t0 is None:
            t0 = max(1, self.ii.min().item()+1)

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                m = (self.ii_inac >= t0 - 3) & (self.jj_inac >= t0 - 3)
                ii = torch.cat([self.ii_inac[m], self.ii], 0)
                jj = torch.cat([self.jj_inac[m], self.jj], 0)
                target = torch.cat([self.target_inac[:,m], self.target], 1)
                weight = torch.cat([self.weight_inac[:,m], self.weight], 1)

            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = 1.0 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            # dense bundle adjustment
            self.video.ba(target, weight, damping, ii, jj, t0, t1,
                itrs=itrs, lm=1e-4, ep=0.1, motion_only=motion_only, cuda=True)

            if self.upsample:
                self.video.upsample(torch.unique(self.ii), upmask)

        self.age += 1

    @autocast(enabled=True)
    def update_structure_only(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7):
        """ run update operator on factor graph: structure only """

        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        self.net, delta, weight, damping, upmask = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                m = (self.ii_inac >= t0 - 3) & (self.jj_inac >= t0 - 3)
                ii = torch.cat([self.ii_inac[m], self.ii], 0)
                jj = torch.cat([self.jj_inac[m], self.jj], 0)
                target = torch.cat([self.target_inac[:,m], self.target], 1)
                weight = torch.cat([self.weight_inac[:,m], self.weight], 1)

            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).contiguous()
            weight = weight.view(-1, ht, wd, 2).contiguous()

            t0=0
            # dense bundle adjustment structure only
            disps = self.video.structure_only_ba(target, weight, damping, ii, jj, t0, t1)

        self.age += 1

    @autocast(enabled=False)
    def update_lowmem(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, steps=8, model_type="droid", use_mono=True):
        """ run update operator on factor graph - reduced memory implementation """

        # alternate corr implementation
        t = self.video.counter.value

        num, rig, ch, ht, wd = self.video.fmaps.shape
        corr_op = AltCorrBlock(self.video.fmaps.view(1, num*rig, ch, ht, wd))

        for step in range(steps):
            # print("Global BA Iteration #{}".format(step+1))
            with CudaTimer("backend", enabled=False):
                with autocast(enabled=False):
                    coords1, mask = self.video.reproject(self.ii, self.jj)
                    motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
                    motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

                s = 8
                for i in range(self.ii.min(), self.jj.max()+1, s):
                    v = (self.ii >= i) & (self.ii < i + s)
                    iis = self.ii[v]
                    jjs = self.jj[v]

                    if v.count_nonzero().item() == 0:
                        continue

                    ht, wd = self.coords0.shape[0:2]

                    with autocast(enabled=True):
                        corr1 = corr_op(coords1[:,v], rig * iis, rig * jjs + (iis == jjs).long())

                        if model_type == "droid":
                            net, delta, weight, damping, upmask = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1, motn[:,v], iis, jjs)
                        else:
                            # meagasam net update, for the megasam net, motion probability is also returned.
                            net, delta, weight, damping, upmask, mot_prob, refined_w = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1, motn[:,v], iis, jjs)
                            weight = mot_prob

                        if self.upsample:
                            self.video.upsample(torch.unique(iis), upmask)

                    self.net[:,v] = net
                    self.target[:,v] = coords1[:,v] + delta.float()
                    self.weight[:,v] = weight.float()
                    self.damping[torch.unique(iis)] = damping

                damping = .2 * self.damping[torch.unique(self.ii)].contiguous() + EP

                if use_inactive:
                    ii = torch.cat([self.ii_inac, self.ii], 0)
                    jj = torch.cat([self.jj_inac, self.jj], 0)
                    target = torch.cat([self.target_inac, self.target], 1)
                    weight = torch.cat([self.weight_inac, self.weight], 1)

                else:
                    ii, jj, target, weight = self.ii, self.jj, self.target, self.weight

                damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP
                target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
                weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

                self.age += 1

                # dense bundle adjustment
                self.video.ba(target, weight, damping, ii, jj, 1, t,
                    itrs=itrs, lm=1e-5, ep=1e-2, motion_only=False, use_mono=use_mono)

                self.video.dirty[:t] = True

    def add_neighborhood_factors(self, t0, t1, r=3):
        """add edges between neighboring frames within radius r"""

        ii, jj = torch.meshgrid(
            torch.arange(t0, t1, device=self.device),
            torch.arange(t0, t1, device=self.device),
            indexing="ij",
        )

        c = 1 if self.video.stereo else 0

        keep = ((ii - jj).abs() > c) & ((ii - jj).abs() <= r)
        self.add_factors(ii[keep], jj[keep])

    def add_proximity_factors(
        self, t0=0, t1=0, rad=2, nms=2, beta=0.25, thresh=16.0, remove=False
    ):
        """add edges to the factor graph based on distance"""

        t = self.video.counter.value
        ix = torch.arange(t0, t)
        jx = torch.arange(t1, t)

        ii, jj = torch.meshgrid(ix, jx, indexing="ij")
        ii = ii.reshape(-1)
        jj = jj.reshape(-1)

        d = self.video.distance(ii, jj, beta=beta).cpu()
        d[ii - rad < jj] = np.inf
        d[d > 100] = np.inf

        ii1 = torch.cat([self.ii, self.ii_bad, self.ii_inac], 0)
        jj1 = torch.cat([self.jj, self.jj_bad, self.jj_inac], 0)
        for i, j in zip(ii1.cpu().numpy(), jj1.cpu().numpy()):
            for di in range(-nms, nms + 1):
                for dj in range(-nms, nms + 1):
                    if abs(di) + abs(dj) <= max(min(abs(i - j) - 2, nms), 0):
                        i1 = i + di
                        j1 = j + dj

                        if (t0 <= i1 < t) and (t1 <= j1 < t):
                            d[(i1 - t0) * (t - t1) + (j1 - t1)] = np.inf

        es = []
        for i in range(t0, t):
            if self.video.stereo:
                es.append((i, i))
                d[(i - t0) * (t - t1) + (i - t1)] = np.inf

            for j in range(max(i - rad - 1, 0), i):
                es.append((i, j))
                es.append((j, i))
                d[(i - t0) * (t - t1) + (j - t1)] = np.inf

        ix = torch.argsort(d)
        for k in ix:
            if d[k] > thresh:
                continue

            if self.max_factors > 0:
                if len(es) > self.max_factors:
                    break

            i = ii[k]
            j = jj[k]

            # bidirectional
            es.append((i, j))
            es.append((j, i))

            for di in range(-nms, nms + 1):
                for dj in range(-nms, nms + 1):
                    if abs(di) + abs(dj) <= max(min(abs(i - j) - 2, nms), 0):
                        i1 = i + di
                        j1 = j + dj

                        if (t0 <= i1 < t) and (t1 <= j1 < t):
                            d[(i1 - t0) * (t - t1) + (j1 - t1)] = np.inf

        ii, jj = torch.as_tensor(es, device=self.device).unbind(dim=-1)
        self.add_factors(ii, jj, remove)

class MultiCameraFactorGraph:
    """Factor graph for multi independent cameras with intra and inter camera constraints"""

    def __init__(self, video, update_op, device="cuda", corr_impl="volume", max_factors=-1, upsample=False):
        self.video = video
        self.update_op = update_op
        self.device = device
        self.max_factors = max_factors
        self.corr_impl = corr_impl
        self.upsample = upsample

        # operator at 1/8 resolution
        self.ht = ht = video.ht // 8
        self.wd = wd = video.wd // 8

        self.coords0 = pops.coords_grid(ht, wd, device=device)
        self.ii = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj = torch.as_tensor([], dtype=torch.long, device=device)
        self.age = torch.as_tensor([], dtype=torch.long, device=device)

        self.corr, self.net, self.inp = None, None, None
        self.damping = 1e-6 * torch.ones_like(self.video.disps)

        self.target = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

        # inactive factors
        self.ii_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.ii_bad = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_bad = torch.as_tensor([], dtype=torch.long, device=device)

        self.target_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

        # self.wide_matcher = WideBaselineMatcher(device=device)

    def add_intra_camera_factors(self, t0, t1, r=3):
        """add edges between neighboring frames within radius r within the same camera """
        ii_all, jj_all = torch.tensor([], device=self.device, dtype=torch.long), torch.tensor([], device=self.device, dtype=torch.long)
        for cam_idx in range(self.video.camera_num):
            ii, jj = torch.meshgrid(
                torch.arange(t0 + cam_idx * self.video.buffer_size, t1 + cam_idx * self.video.buffer_size, device=self.device),
                torch.arange(t0 + cam_idx * self.video.buffer_size, t1 + cam_idx * self.video.buffer_size, device=self.device),
                indexing="ij",
            )

            keep = ((ii - jj).abs() > 0) & ((ii - jj).abs() <= r)
            ii_all = torch.cat([ii_all, ii[keep]], dim=0)
            jj_all = torch.cat([jj_all, jj[keep]], dim=0)

        self.add_factors(ii_all, jj_all)

    def add_synchronized_inter_camera_factors(self, t0, t1):
        """add edges between synchronized frames across different cameras """
        ii_all, jj_all = torch.tensor([], device=self.device, dtype=torch.long), torch.tensor([], device=self.device, dtype=torch.long)
        target_all = torch.zeros([1,0,self.ht,self.wd,2], device=self.device, dtype=torch.float)
        conf_all = torch.zeros([1,0,self.ht,self.wd,2], device=self.device, dtype=torch.float)
        for src_cam_idx in range(self.video.camera_num):
            src_offset = src_cam_idx * self.video.buffer_size
            for tgt_cam_idx in range(self.video.camera_num):
                if src_cam_idx == tgt_cam_idx:
                    continue  # Skip self-connections

                tgt_offset = tgt_cam_idx * self.video.buffer_size

                ii, jj = torch.meshgrid(
                    torch.arange(t0 + src_offset, t1 + src_offset, device=self.device),
                    torch.arange(t0 + tgt_offset, t1 + tgt_offset, device=self.device),
                    indexing="ij",
                )

                # make co-visibility judge
                ii = ii.reshape(-1)
                jj = jj.reshape(-1)
                sync_mask = (ii - src_offset) == (jj - tgt_offset)
                ii = ii[sync_mask]
                jj = jj[sync_mask]
                src_imgs = self.video.images[ii].flip(1).permute(0, 2, 3, 1)  # BGR->RGB, (N,3,H,W)->(N,H,W,3)
                tgt_imgs = self.video.images[jj].flip(1).permute(0, 2, 3, 1)  # BGR->RGB, (N,3,H,W)->(N,H,W,3)
                flow, cov = self.wide_matcher.predict(src_imgs, tgt_imgs)
                # down-scale to 8.
                flow_down, cov_down = self.wide_matcher.downsample_flow(flow, cov, scale=8)
                flow_down = flow_down.permute(0,2,3,1).unsqueeze(0)
                cov_down = cov_down.unsqueeze(-1).expand(-1,-1,-1,2).unsqueeze(0)
                target = self.coords0 + flow_down
                conf = cov_down
                cov_down = torch.where(cov_down < 0.5, torch.zeros_like(cov_down), cov_down)
                total_pixels = cov_down.shape[2] * cov_down.shape[3] * cov_down.shape[4]
                keep = torch.ones(cov_down.shape[1], dtype=torch.bool, device=self.device)
                for i in range(cov_down.shape[1]):
                    non_zero_count = (cov_down[:, i] > 0).sum().item()
                    if non_zero_count < total_pixels / 3:
                        keep[i] = False
                ii_all = torch.cat([ii_all, ii[keep]], dim=0)
                jj_all = torch.cat([jj_all, jj[keep]], dim=0)
                target_all = torch.cat([target_all, target[:,keep]], dim=1)
                conf_all = torch.cat([conf_all, conf[:,keep]], dim=1)

        ii, jj = self.add_factors(ii_all, jj_all)
        # create mask showing which elements from ii_all, jj_all were kept after filtering
        mask = torch.zeros(len(ii_all), dtype=torch.bool, device=self.device)
        for idx in range(len(ii_all)):
            mask[idx] = ((ii_all[idx] == ii) & (jj_all[idx] == jj)).any()
        target_keep = target_all[:,mask]
        conf_keep = conf_all[:,mask]

        # return the added edges
        return ii, jj, target_keep, conf_keep

    def add_proximity_factors(self, t0=0, t1=0, rad=2, nms=2, beta=0.25, thresh=16.0, remove=False):
        """add edges to the factor graph based on distance
        t0, t1: the searching range for source and target frames
        """
        t = self.video.counter.value
        es_all = []

        # Intra-camera connections
        for cam_idx in range(self.video.camera_num):
            offset = cam_idx * self.video.buffer_size
            cam_t0 = t0 + offset
            cam_t = t + offset
            cam_t1 = t1 + offset
            ix = torch.arange(cam_t0, cam_t)
            jx = torch.arange(cam_t1, cam_t)

            ii, jj = torch.meshgrid(ix, jx, indexing="ij")
            ii = ii.reshape(-1)
            jj = jj.reshape(-1)

            # d is not the spatial distance, but the reprojection error
            d = self.video.distance(ii, jj, beta=beta).cpu()
            d[ii - rad < jj] = np.inf
            d[d > 100] = np.inf
            # existing edges
            ii1 = torch.cat([self.ii, self.ii_bad, self.ii_inac], 0)
            jj1 = torch.cat([self.jj, self.jj_bad, self.jj_inac], 0)
            for i, j in zip(ii1.cpu().numpy(), jj1.cpu().numpy()):
                for di in range(-nms, nms + 1):
                    for dj in range(-nms, nms + 1):
                        if abs(di) + abs(dj) <= max(min(abs(i - j) - 2, nms), 0):
                            i1 = i + di
                            j1 = j + dj

                            if (cam_t0 <= i1 < cam_t) and (cam_t1 <= j1 < cam_t):
                                d[(i1 - cam_t0) * (cam_t - cam_t1) + (j1 - cam_t1)] = np.inf

            es = []
            for i in range(cam_t0, cam_t):
                for j in range(max(i - rad - 1, 0 + offset), i):
                    es.append((i, j))
                    es.append((j, i))
                    d[(i - cam_t0) * (cam_t - cam_t1) + (j - cam_t1)] = np.inf

            ix = torch.argsort(d)
            for k in ix:
                if d[k] > thresh:
                    break

                # if self.max_factors > 0:
                #     if len(es) > self.max_factors:
                #         break

                i = ii[k]
                j = jj[k]

                # bidirectional
                es.append((i, j))
                es.append((j, i))

                for di in range(-nms, nms + 1):
                    for dj in range(-nms, nms + 1):
                        if abs(di) + abs(dj) <= max(min(abs(i - j) - 2, nms), 0):
                            i1 = i + di
                            j1 = j + dj

                            if (cam_t0 <= i1 < cam_t) and (cam_t1 <= j1 < cam_t):
                                d[(i1 - cam_t0) * (cam_t - cam_t1) + (j1 - cam_t1)] = np.inf

            # Accumulate intra-camera edges
            es_all.extend(es)

        # Inter-camera connections - each camera interacts with all other cameras
        # TODO: we will use some more robust matching module(or feed forward model.)
        for src_cam_idx in range(self.video.camera_num):
            src_offset = src_cam_idx * self.video.buffer_size
            cam_t0 = t0 + src_offset
            cam_t = t + src_offset

            # Connect to all other cameras (not just next one)
            for tgt_cam_idx in range(self.video.camera_num):
                if src_cam_idx == tgt_cam_idx:
                    continue  # Skip self-connections

                tgt_offset = tgt_cam_idx * self.video.buffer_size
                other_cam_t1 = t1 + tgt_offset
                other_cam_t = t + tgt_offset

                ix = torch.arange(cam_t0, cam_t)
                jx = torch.arange(other_cam_t1, other_cam_t)

                ii, jj = torch.meshgrid(ix, jx, indexing="ij")
                ii = ii.reshape(-1)
                jj = jj.reshape(-1)

                # d is not the spatial distance, but the reprojection error
                d = self.video.distance(ii, jj, beta=beta).cpu()
                # For inter-camera, don't filter by temporal distance (different cameras)
                d[d > 100] = np.inf

                # Calculate correct dimensions for index mapping
                other_width = other_cam_t - other_cam_t1

                # For inter-camera connections, suppress existing inter-camera edges only
                # No temporal relationship considerations - only geometric distance matters
                ii1 = torch.cat([self.ii, self.ii_bad, self.ii_inac], 0)
                jj1 = torch.cat([self.jj, self.jj_bad, self.jj_inac], 0)

                # Mark existing inter-camera edges between this camera pair as used
                for i, j in zip(ii1.cpu().numpy(), jj1.cpu().numpy()):
                    i_in_cam = (cam_t0 <= i < cam_t)
                    j_in_other_cam = (other_cam_t1 <= j < other_cam_t)

                    if i_in_cam and j_in_other_cam:
                        # Simply mark the exact existing edge as used (no neighborhood suppression)
                        idx = (i - cam_t0) * other_width + (j - other_cam_t1)
                        if idx < len(d):
                            d[idx] = np.inf

                es = []
                ix = torch.argsort(d)
                for k in ix:
                    if d[k] > thresh:
                        break

                    # if self.max_factors > 0:
                    #     if len(es) > self.max_factors:
                    #         break

                    i = ii[k]
                    j = jj[k]

                    # bidirectional
                    es.append((i, j))
                    es.append((j, i))

                    # For inter-camera, simply mark this specific connection as used
                    # No neighborhood suppression since temporal proximity doesn't apply
                    idx = (i - cam_t0) * other_width + (j - other_cam_t1)
                    if idx < len(d):
                        d[idx] = np.inf

                if es:  # Only add factors if we found valid connections
                    es_all.extend(es)

        # Add all collected edges (both intra and inter camera) at once
        if es_all:
            ii, jj = torch.as_tensor(es_all, device=self.device).unbind(dim=-1)
            self.add_factors(ii, jj, remove)

    def balance_edges(self, ii, jj):
        """Balance newly added edges: preserve all intra-camera edges, balance inter-camera edges across pairs

        Args:
            ii, jj: newly added edge indices

        Returns:
            ii, jj: balanced edge indices
        """
        if len(ii) == 0:
            return ii, jj

        # Separate intra-camera and inter-camera edges
        intra_mask = (ii // self.video.buffer_size) == (jj // self.video.buffer_size)
        inter_mask = ~intra_mask

        ii_intra = ii[intra_mask]
        jj_intra = jj[intra_mask]
        ii_inter = ii[inter_mask]
        jj_inter = jj[inter_mask]

        # Balance inter-camera edges across camera pairs
        if len(ii_inter) > 0:
            # Group inter-camera edges by camera pair (src_cam, tgt_cam)
            cam_pairs = {}
            for idx, (i, j) in enumerate(zip(ii_inter.cpu().numpy(), jj_inter.cpu().numpy())):
                src_cam = i // self.video.buffer_size
                tgt_cam = j // self.video.buffer_size
                pair_key = (min(src_cam, tgt_cam), max(src_cam, tgt_cam))

                if pair_key not in cam_pairs:
                    cam_pairs[pair_key] = []
                cam_pairs[pair_key].append(idx)

            # Calculate target edges per camera pair
            num_pairs = len(cam_pairs)
            if num_pairs > 0:
                # Allocate edges evenly across camera pairs
                # edges_per_pair = max(1, len(ii_inter) // num_pairs)
                inter_allowed_num = self.max_factors - len(ii_intra) if self.max_factors > 0 else len(ii_inter)
                edges_per_pair = max(1, inter_allowed_num // num_pairs)

                balanced_indices = []
                for pair_key, indices in cam_pairs.items():
                    # Keep up to edges_per_pair edges for this camera pair
                    balanced_indices.extend(indices[:edges_per_pair])

                # Convert back to tensor indices
                balanced_indices = torch.tensor(balanced_indices, device=self.device)
                ii_inter = ii_inter[balanced_indices]
                jj_inter = jj_inter[balanced_indices]

                print(f"Balanced inter-camera edges: {len(ii_inter)} edges across {num_pairs} camera pairs")

        # Combine intra and balanced inter edges
        ii_balanced = torch.cat([ii_intra, ii_inter], dim=0)
        jj_balanced = torch.cat([jj_intra, jj_inter], dim=0)

        return ii_balanced, jj_balanced

    @autocast(enabled=True)
    def add_factors(self, ii, jj, remove=False):
        """add edges to factor graph"""

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii, dtype=torch.long, device=self.device)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj, dtype=torch.long, device=self.device)

        # remove duplicate edges
        ii, jj = self.__filter_repeated_edges(ii, jj)

        if ii.shape[0] == 0:
            return

        ii, jj = self.balance_edges(ii, jj)

        # place limit on number of factors
        if (
            self.max_factors > 0
            and self.ii.shape[0] + ii.shape[0] > self.max_factors
            and self.corr is not None
            and remove
        ):

            ix = torch.arange(len(self.age))[torch.argsort(self.age).cpu()]
            # remove oldest edges
            self.rm_factors(ix >= self.max_factors - ii.shape[0], store=True)

        net = self.video.nets[ii].to(self.device).unsqueeze(0)

        # correlation volume for new edges
        if self.corr_impl == "volume":
            c = (ii == jj).long()
            fmap1 = self.video.fmaps[ii].to(self.device).unsqueeze(0)
            fmap2 = self.video.fmaps[jj].to(self.device).unsqueeze(0)
            corr = CorrBlock(fmap1, fmap2)
            self.corr = corr if self.corr is None else self.corr.cat(corr)

            inp = self.video.inps[ii].to(self.device).unsqueeze(0)
            self.inp = inp if self.inp is None else torch.cat([self.inp, inp], 1)

        with autocast(enabled=False):
            target, _ = self.video.reproject(ii, jj)
            weight = torch.zeros_like(target)

        self.ii = torch.cat([self.ii, ii], 0)
        self.jj = torch.cat([self.jj, jj], 0)
        self.age = torch.cat([self.age, torch.zeros_like(ii)], 0)

        # reprojection factors
        self.net = net if self.net is None else torch.cat([self.net, net], 1)

        self.target = torch.cat([self.target, target], 1)
        self.weight = torch.cat([self.weight, weight], 1)
        return (ii, jj)

    @autocast(enabled=True)
    def update_structure_only(self, t0=0, t1=None, itrs=2, use_inactive=False, EP=1e-7, model_type='droid',
                              prior_depth=False):
        """ run update operator on factor graph: structure only """

        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        if model_type == "droid":
            self.net, delta, weight, damping, upmask = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
        else:
            # megasam net update, for the megasam net, motion probability is also returned.
            self.net, delta, weight, damping, upmask, mot_prob, refined_w = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
            weight = mot_prob

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                m = (self.ii_inac >= t0 - 3) & (self.jj_inac >= t0 - 3)
                ii = torch.cat([self.ii_inac[m], self.ii], 0)
                jj = torch.cat([self.jj_inac[m], self.jj], 0)
                target = torch.cat([self.target_inac[:,m], self.target], 1)
                weight = torch.cat([self.weight_inac[:,m], self.weight], 1)

            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).contiguous()
            weight = weight.view(-1, ht, wd, 2).contiguous()

            if prior_depth:
                self.video.structure_only_ba_prior_depth(target, weight, damping, ii, jj, t0, t1)
            else:
                self.video.structure_only_ba(target, weight, damping, ii, jj, t0, t1)
        self.age += 1

    def __nms_dual(self, camera_id, ix, jx, d, nms):
        """Non-maximal suppression for dual camera"""
        # Simplified NMS - keep edges with smallest distance
        raise NotImplementedError("NMS for dual camera not implemented yet.")

    @autocast(enabled=True)
    def update(self,t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, motion_only=False,
               model_type='droid', prior_depth=False):
        """Bundle adjustment for multi camera system. optimize both camera poses and scene structure"""
        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        if model_type == "droid":
            self.net, delta, weight, damping, upmask = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
        else:
            # megasam net update, for the megasam net, motion probability is also returned.
            self.net, delta, weight, damping, upmask, mot_prob, refined_w = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
            weight = mot_prob

        # fixed frame
        t0 = max(t0, (self.ii % self.video.buffer_size).min().item()+1)

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                target, weight = self.target, self.weight
                ii, jj = self.ii, self.jj
                for cam_idx in range(self.video.camera_num):
                    buf_size = self.video.buffer_size
                    offset = cam_idx * self.video.buffer_size
                    m = (self.ii_inac >= t0 - 3 + offset) & \
                        (self.ii_inac < buf_size + offset) & \
                        (self.jj_inac >= t0 - 3 + offset) & \
                        (self.jj_inac < buf_size + offset)
                    ii = torch.cat([self.ii_inac[m], ii], 0)
                    jj = torch.cat([self.jj_inac[m], jj], 0)
                    target = torch.cat([self.target_inac[:,m], target], 1)
                    weight = torch.cat([self.weight_inac[:,m], weight], 1)
            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            # dense bundle adjustment
            self.video.ba(target, weight, damping, ii, jj, t0, t1,
                itrs=itrs, lm=1e-4, ep=0.1, motion_only=motion_only, prior_depth=prior_depth)

            if self.upsample:
                self.video.upsample(torch.unique(self.ii), upmask)

        self.age += 1

    @autocast(enabled=False)
    def update_lowmem(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, steps=8,
                      model_type="droid"):
        """ run update operator on factor graph - reduced memory implementation for multi-camera """

        # alternate corr implementation for multi-camera
        t = self.video.counter.value

        num, ch, ht, wd = self.video.fmaps.shape
        corr_op = AltCorrBlock(self.video.fmaps.view(1, num, ch, ht, wd))

        for step in range(steps):
            # print("Multi-camera Global BA Iteration #{}".format(step+1))
            with CudaTimer("backend", enabled=False):
                with autocast(enabled=False):
                    coords1, mask = self.video.reproject(self.ii, self.jj)
                    motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
                    motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

                s = 8
                for i in range(self.ii.min(), self.jj.max()+1, s):
                    v = (self.ii >= i) & (self.ii < i + s)
                    iis = self.ii[v]
                    jjs = self.jj[v]

                    if v.count_nonzero().item() == 0:
                        continue

                    ht, wd = self.coords0.shape[0:2]

                    with autocast(enabled=True):
                        corr1 = corr_op(coords1[:,v], iis, jjs)

                        if model_type == "droid":
                            net, delta, weight, damping, upmask = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1,
                                             motn[:,v], iis, jjs)
                        else:
                            # megasam net update, for the megasam net, motion probability is also returned.
                            net, delta, weight, damping, upmask, mot_prob, refined_w = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1,
                                             motn[:,v], iis, jjs)
                            weight = mot_prob

                        if self.upsample:
                            self.video.upsample(torch.unique(iis), upmask)

                    self.net[:,v] = net
                    self.target[:,v] = coords1[:,v] + delta.float()
                    self.weight[:,v] = weight.float()
                    self.damping[torch.unique(iis)] = damping

                damping = .2 * self.damping[torch.unique(self.ii)].contiguous() + EP

                if use_inactive:
                    target, weight = self.target, self.weight
                    ii, jj = self.ii, self.jj
                    for cam_idx in range(self.video.camera_num):
                        buf_size = self.video.buffer_size
                        offset = cam_idx * buf_size
                        # Include inactive edges for each camera
                        m = (self.ii_inac >= offset) & (self.ii_inac < buf_size + offset) & \
                            (self.jj_inac >= offset) & (self.jj_inac < buf_size + offset)
                        ii = torch.cat([self.ii_inac[m], ii], 0)
                        jj = torch.cat([self.jj_inac[m], jj], 0)
                        target = torch.cat([self.target_inac[:,m], target], 1)
                        weight = torch.cat([self.weight_inac[:,m], weight], 1)
                else:
                    ii, jj, target, weight = self.ii, self.jj, self.target, self.weight

                damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP
                target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
                weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

                self.age += 1

                # dense bundle adjustment for all cameras
                # For multi-camera, optimize all frames from the first frame of each camera
                self.video.ba(target, weight, damping, ii, jj, t0, t1,
                    itrs=itrs, lm=1e-5, ep=1e-2, motion_only=False)

                # Mark all frames as dirty across all cameras
                for cam_idx in range(self.video.camera_num):
                    offset = cam_idx * self.video.buffer_size
                    self.video.dirty[offset:offset+t] = True

    @autocast(enabled=True)
    def update_init(self,t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, motion_only=False,
                    ii=None, jj=None, target=None, conf=None,
                    model_type='droid'):
        """Bundle adjustment for multi camera system. optimize both camera poses and scene structure"""
        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        if model_type == "droid":
            self.net, delta, weight, damping, upmask = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
        else:
            # megasam net update, for the megasam net, motion probability is also returned.
            self.net, delta, weight, damping, upmask, mot_prob, refined_w = \
                self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
            weight = mot_prob

        if ii is not None and jj is not None and target is not None:
            # use the provided ii, jj, target of inter-camera connections.
            # create mask showing which elements in self.ii, self.jj correspond to the input ii, jj
            select_index = torch.zeros(len(self.ii), dtype=torch.bool, device=self.device)
            for idx in range(len(ii)):
                select_index |= (self.ii == ii[idx]) & (self.jj == jj[idx])

        # fixed frame
        if t0 is None:
            t0 = max(1, (self.ii % self.video.buffer_size).min().item()+1)

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            # apply inter-camera flow update
            self.target[:,select_index] = target
            self.weight[:,select_index] = self.weight[:,select_index].max() * conf
            # max_scale = self.weight[:,select_index].max()
            # self.weight[:,select_index] = cov_down * max_scale

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                target, weight = self.target, self.weight
                ii, jj = self.ii, self.jj
                for cam_idx in range(self.video.camera_num):
                    buf_size = self.video.buffer_size
                    offset = cam_idx * self.video.buffer_size
                    m = (self.ii_inac >= t0 - 3 + offset) & \
                        (self.ii_inac < buf_size + offset) & \
                        (self.jj_inac >= t0 - 3 + offset) & \
                        (self.jj_inac < buf_size + offset)
                    ii = torch.cat([self.ii_inac[m], ii], 0)
                    jj = torch.cat([self.jj_inac[m], jj], 0)
                    target = torch.cat([self.target_inac[:,m], target], 1)
                    weight = torch.cat([self.weight_inac[:,m], weight], 1)
            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            # dense bundle adjustment
            self.video.ba(target, weight, damping, ii, jj, t0, t1,
                itrs=itrs, lm=1e-4, ep=0.1, motion_only=motion_only)

            if self.upsample:
                self.video.upsample(torch.unique(self.ii), upmask)

        self.age += 1

    @autocast(enabled=False)
    def update_lowmem(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, steps=8,
                      model_type="droid"):
        """ run update operator on factor graph - reduced memory implementation for multi-camera """

        # alternate corr implementation for multi-camera
        t = self.video.counter.value

        num, ch, ht, wd = self.video.fmaps.shape
        corr_op = AltCorrBlock(self.video.fmaps.view(1, num, ch, ht, wd))

        for step in range(steps):
            # print("Multi-camera Global BA Iteration #{}".format(step+1))
            with CudaTimer("backend", enabled=False):
                with autocast(enabled=False):
                    coords1, mask = self.video.reproject(self.ii, self.jj)
                    motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
                    motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

                s = 8
                for i in range(self.ii.min(), self.jj.max()+1, s):
                    v = (self.ii >= i) & (self.ii < i + s)
                    iis = self.ii[v]
                    jjs = self.jj[v]

                    if v.count_nonzero().item() == 0:
                        continue

                    ht, wd = self.coords0.shape[0:2]

                    with autocast(enabled=True):
                        corr1 = corr_op(coords1[:,v], iis, jjs)

                        if model_type == "droid":
                            net, delta, weight, damping, upmask = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1,
                                             motn[:,v], iis, jjs)
                        else:
                            # megasam net update, for the megasam net, motion probability is also returned.
                            net, delta, weight, damping, upmask, mot_prob, refined_w = \
                                self.update_op(self.net[:,v], self.video.inps[None,iis], corr1,
                                             motn[:,v], iis, jjs)
                            weight = mot_prob

                        if self.upsample:
                            self.video.upsample(torch.unique(iis), upmask)

                    self.net[:,v] = net
                    self.target[:,v] = coords1[:,v] + delta.float()
                    self.weight[:,v] = weight.float()
                    self.damping[torch.unique(iis)] = damping

                damping = .2 * self.damping[torch.unique(self.ii)].contiguous() + EP

                if use_inactive:
                    target, weight = self.target, self.weight
                    ii, jj = self.ii, self.jj
                    for cam_idx in range(self.video.camera_num):
                        buf_size = self.video.buffer_size
                        offset = cam_idx * buf_size
                        # Include inactive edges for each camera
                        m = (self.ii_inac >= offset) & (self.ii_inac < buf_size + offset) & \
                            (self.jj_inac >= offset) & (self.jj_inac < buf_size + offset)
                        ii = torch.cat([self.ii_inac[m], ii], 0)
                        jj = torch.cat([self.jj_inac[m], jj], 0)
                        target = torch.cat([self.target_inac[:,m], target], 1)
                        weight = torch.cat([self.weight_inac[:,m], weight], 1)
                else:
                    ii, jj, target, weight = self.ii, self.jj, self.target, self.weight

                damping = .2 * self.damping[torch.unique(ii)].contiguous() + EP
                target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
                weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

                self.age += 1

                # dense bundle adjustment for all cameras
                # For multi-camera, optimize all frames from the first frame of each camera
                self.video.ba(target, weight, damping, ii, jj, t0, t1,
                    itrs=itrs, lm=1e-5, ep=1e-2, motion_only=False)

                # Mark all frames as dirty across all cameras
                for cam_idx in range(self.video.camera_num):
                    offset = cam_idx * self.video.buffer_size
                    self.video.dirty[offset:offset+t] = True

    def print_edges(self, cross_camera=False, save_path=None):
        """ Print out all edges in the factor graph and optionally save counts to file """
        # Count intra-camera and inter-camera edges
        intra_count = 0
        inter_count = 0

        for e in zip(self.ii.cpu().numpy(), self.jj.cpu().numpy()):
            if abs((e[0] // self.video.buffer_size) - (e[1] // self.video.buffer_size)) >= 1:
                inter_count += 1
                if cross_camera:
                    print("Inter-camera edge: {} <-> {}".format(e[0], e[1]))
            else:
                intra_count += 1
                if cross_camera:
                    print("Intra-camera edge: {} <-> {}".format(e[0], e[1]))

        if not cross_camera:
            print("Intra-camera edges: {}, Inter-camera edges: {}, Total edges: {}".format(
                intra_count, inter_count, len(self.ii)))

        # Save edge counts to file if save_path is provided
        if save_path is not None:
            with open(save_path, 'a') as f:
                f.write(f"{intra_count} {inter_count} {len(self.ii)}\n")
            print(f"Edge counts saved to: {save_path}")

    def get_edges(self):
        es_intra = []
        es_inter = []
        """ return both intra-camera and inter-camera edges """
        for e in zip(self.ii.cpu().numpy(), self.jj.cpu().numpy()):
            if abs((e[0] // self.video.buffer_size) - (e[1] // self.video.buffer_size)) >= 1:
                es_inter.append((e[0], e[1]))
            else:
                es_intra.append((e[0], e[1]))
        return es_intra, es_inter

    def filter_edges(self):
        """ remove bad edges """
        raise NotImplementedError("Filter edges not implemented yet.")

    def __filter_repeated_edges(self, ii, jj):
        """remove duplicate edges"""
        # filter if (ii, jj) insersect with any active edge
        if len(self.ii) > 0:
            mask = ((ii[:, None] == self.ii) & (jj[:, None] == self.jj)).any(dim=-1)
            ii = ii[~mask]
            jj = jj[~mask]

        # filter if (ii, jj) intersect with any inactive edge
        if len(self.ii_inac) > 0:
            mask = ((ii[:, None] == self.ii_inac) & (jj[:, None] == self.jj_inac)).any(
                dim=-1
            )
            ii = ii[~mask]
            jj = jj[~mask]

        return ii, jj

    @autocast(enabled=True)
    def rm_factors(self, mask, store=False):
        """ drop edges from factor graph """

        # store estimated factors
        if store:
            self.ii_inac = torch.cat([self.ii_inac, self.ii[mask]], 0)
            self.jj_inac = torch.cat([self.jj_inac, self.jj[mask]], 0)
            self.target_inac = torch.cat([self.target_inac, self.target[:,mask]], 1)
            self.weight_inac = torch.cat([self.weight_inac, self.weight[:,mask]], 1)

        self.ii = self.ii[~mask]
        self.jj = self.jj[~mask]
        self.age = self.age[~mask]
        if torch.any(self.ii == 511) or torch.any(self.jj == 511):
            print("Warning: frame index 511 found in inter-camera factor addition.")

        if self.corr_impl == "volume":
            self.corr = self.corr[~mask]

        if self.net is not None:
            self.net = self.net[:,~mask]

        if self.inp is not None:
            self.inp = self.inp[:,~mask]

        self.target = self.target[:,~mask]
        self.weight = self.weight[:,~mask]

    @autocast(enabled=True)
    def rm_keyframe(self, ix):
        """ drop edges from factor graph for both inter and intra cameras """
        t = self.video.counter.value
        for cam_idx in range(self.video.camera_num):
            offset = cam_idx * self.video.buffer_size
            update_ix0 = ix + offset
            update_idx1 = t-1 + offset
            self.video.images[update_ix0 : update_idx1] = self.video.images[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.poses[update_ix0 : update_idx1] = self.video.poses[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.disps[update_ix0 : update_idx1] = self.video.disps[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.disps_sens[update_ix0 : update_idx1] = self.video.disps_sens[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.intrinsics[update_ix0 : update_idx1] = self.video.intrinsics[update_ix0 + 1 : update_idx1 + 1].clone()

            self.video.nets[update_ix0 : update_idx1] = self.video.nets[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.inps[update_ix0 : update_idx1] = self.video.inps[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.fmaps[update_ix0 : update_idx1] = self.video.fmaps[update_ix0 + 1 : update_idx1 + 1].clone()
            self.video.tstamp[update_ix0 : update_idx1] = self.video.tstamp[update_ix0 + 1 : update_idx1 + 1].clone()

            m = (self.ii_inac == update_ix0) | (self.jj_inac == update_ix0)
            ii_mask = (self.ii_inac >= update_ix0) & (self.ii_inac < offset + self.video.buffer_size)
            jj_mask = (self.jj_inac >= update_ix0) & (self.jj_inac < offset + self.video.buffer_size)
            self.ii_inac[ii_mask] -= 1
            self.jj_inac[jj_mask] -= 1

            if torch.any(m):
                self.ii_inac = self.ii_inac[~m]
                self.jj_inac = self.jj_inac[~m]
                self.target_inac = self.target_inac[:, ~m]
                self.weight_inac = self.weight_inac[:, ~m]

            m = (self.ii == update_ix0) | (self.jj == update_ix0)
            ii_mask = (self.ii >= update_ix0) & (self.ii < offset + self.video.buffer_size)
            jj_mask = (self.jj >= update_ix0) & (self.jj < offset + self.video.buffer_size)
            self.ii[ii_mask] -= 1
            self.jj[jj_mask] -= 1
            self.rm_factors(m, store=False)

class CustomFactorGraph:
    """
    Simplified version of FactorGraph
    """
    def __init__(self, video, update_op, device="cuda", corr_impl="volume", max_factors=-1, upsample=False):
        self.video = video
        self.update_op = update_op
        self.device = device
        self.max_factors = max_factors
        self.corr_impl = corr_impl
        self.upsample = upsample

        # operator at 1/8 resolution
        self.ht = ht = video.ht // 8
        self.wd = wd = video.wd // 8

        self.coords0 = pops.coords_grid(ht, wd, device=device)
        self.ii = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj = torch.as_tensor([], dtype=torch.long, device=device)
        self.age = torch.as_tensor([], dtype=torch.long, device=device)

        self.corr, self.net, self.inp = None, None, None
        self.damping = 1e-6 * torch.ones_like(self.video.disps)

        self.target = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

        # inactive factors
        self.ii_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_inac = torch.as_tensor([], dtype=torch.long, device=device)
        self.ii_bad = torch.as_tensor([], dtype=torch.long, device=device)
        self.jj_bad = torch.as_tensor([], dtype=torch.long, device=device)

        self.target_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

    def __filter_repeated_edges(self, ii, jj):
        """remove duplicate edges"""
        # filter if (ii, jj) insersect with any active edge
        if len(self.ii) > 0:
            mask = ((ii[:, None] == self.ii) & (jj[:, None] == self.jj)).any(dim=-1)
            ii = ii[~mask]
            jj = jj[~mask]

        # filter if (ii, jj) intersect with any inactive edge
        if len(self.ii_inac) > 0:
            mask = ((ii[:, None] == self.ii_inac) & (jj[:, None] == self.jj_inac)).any(
                dim=-1
            )
            ii = ii[~mask]
            jj = jj[~mask]

        return ii, jj

    def filter_edges(self):
        """ remove bad edges """
        conf = torch.mean(self.weight, dim=[0,2,3,4])
        mask = (torch.abs(self.ii-self.jj) > 2) & (conf < 0.001)

        self.ii_bad = torch.cat([self.ii_bad, self.ii[mask]])
        self.jj_bad = torch.cat([self.jj_bad, self.jj[mask]])
        self.rm_factors(mask, store=False)

    def clear_edges(self):
        self.rm_factors(self.ii >= 0)
        self.net = None
        self.inp = None

    @autocast(enabled=True)
    def add_factors(self, ii, jj, remove=False):
        """add edges to factor graph"""

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii, dtype=torch.long, device=self.device)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj, dtype=torch.long, device=self.device)

        # remove duplicate edges
        ii, jj = self.__filter_repeated_edges(ii, jj)

        if ii.shape[0] == 0:
            return

        # place limit on number of factors
        if (
            self.max_factors > 0
            and self.ii.shape[0] + ii.shape[0] > self.max_factors
            and self.corr is not None
            and remove
        ):

            ix = torch.arange(len(self.age))[torch.argsort(self.age).cpu()]
            self.rm_factors(ix >= self.max_factors - ii.shape[0], store=True)

        net = self.video.nets[ii].to(self.device).unsqueeze(0)

        # correlation volume for new edges
        if self.corr_impl == "volume":
            c = (ii == jj).long()
            # workaround for multiple camera settings
            fmap1 = self.video.fmaps[ii] if self.video.fmaps.ndim==4 else self.video.fmaps[ii, 0]
            fmap2 = self.video.fmaps[jj] if self.video.fmaps.ndim==4 else self.video.fmaps[jj, c]
            fmap1 = fmap1.to(self.device).unsqueeze(0)
            fmap2 = fmap2.to(self.device).unsqueeze(0)
            corr = CorrBlock(fmap1, fmap2)
            self.corr = corr if self.corr is None else self.corr.cat(corr)

            inp = self.video.inps[ii].to(self.device).unsqueeze(0)
            self.inp = inp if self.inp is None else torch.cat([self.inp, inp], 1)

        with autocast(enabled=False):
            target, _ = self.video.reproject(ii, jj)
            weight = torch.zeros_like(target)

        self.ii = torch.cat([self.ii, ii], 0)
        self.jj = torch.cat([self.jj, jj], 0)
        self.age = torch.cat([self.age, torch.zeros_like(ii)], 0)

        # reprojection factors
        self.net = net if self.net is None else torch.cat([self.net, net], 1)

        self.target = torch.cat([self.target, target], 1)
        self.weight = torch.cat([self.weight, weight], 1)


    def get_edges(self):
        es = []
        for i, j in zip(self.ii.cpu().numpy(), self.jj.cpu().numpy()):
            es.append((i, j))
        return es, None

    @autocast(enabled=True)
    def update(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, motion_only=False, model_type="droid"):
        """ run update operator on factor graph """

        # motion features
        with autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motn = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motn = motn.permute(0,1,4,2,3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)

        if model_type == "droid":
            self.net, delta, weight, damping, upmask = \
                    self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj)
        else:
            # meagasam net update, for the megasam net, motion probability is also returned.
            self.net, delta, weight, damping, upmask, mot_prob, refined_w = \
                    (self.update_op(self.net, self.inp, corr, motn, self.ii, self.jj))
            weight = mot_prob

        if t0 is None:
            t0 = max(1, self.ii.min().item()+1)

        with autocast(enabled=False):
            self.target = coords1 + delta.to(dtype=torch.float)
            self.weight = weight.to(dtype=torch.float)

            ht, wd = self.coords0.shape[0:2]
            self.damping[torch.unique(self.ii)] = damping

            if use_inactive:
                m = (self.ii_inac >= t0 - 3) & (self.jj_inac >= t0 - 3)
                ii = torch.cat([self.ii_inac[m], self.ii], 0)
                jj = torch.cat([self.jj_inac[m], self.jj], 0)
                target = torch.cat([self.target_inac[:,m], self.target], 1)
                weight = torch.cat([self.weight_inac[:,m], self.weight], 1)

            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight


            damping = 1.0 * self.damping[torch.unique(ii)].contiguous() + EP

            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            # dense bundle adjustment
            self.video.single_ba(target, weight, damping, ii, jj, t0, t1,
                itrs=itrs, lm=1e-4, ep=0.1, motion_only=motion_only, use_mono=False, cuda=True)

            if self.upsample:
                self.video.upsample(torch.unique(self.ii), upmask)

        self.age += 1