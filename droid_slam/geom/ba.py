import lietorch
import torch
import torch.nn.functional as F

from .chol import block_solve, schur_solve
import geom.projective_ops as pops

from torch_scatter import scatter_sum

# utility functions for scattering ops
def safe_scatter_add_mat(A, ii, jj, n, m):
    v = (ii >= 0) & (jj >= 0) & (ii < n) & (jj < m)
    return scatter_sum(A[:,v], ii[v]*m + jj[v], dim=1, dim_size=n*m)

def safe_scatter_add_vec(b, ii, n):
    v = (ii >= 0) & (ii < n)
    return scatter_sum(b[:,v], ii[v], dim=1, dim_size=n)

# apply retraction operator to inv-depth maps
def disp_retr(disps, dz, ii):
    ii = ii.to(device=dz.device)
    return disps + scatter_sum(dz, ii, dim=1, dim_size=disps.shape[1])

# apply retraction operator to poses
def pose_retr(poses, dx, ii):
    ii = ii.to(device=dx.device)
    return poses.retr(scatter_sum(dx, ii, dim=1, dim_size=poses.shape[1]))

def safe_scatter_add_vec_multi(b, ii, n):
    v = (ii >= 0) & (ii < n)
    return scatter_sum(b[:,v], ii[v], dim=1, dim_size=n)

def BA(target, weight, eta, poses, disps, intrinsics, ii, jj, fixedp=1, rig=1):
    """ Full Bundle Adjustment """

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    ### 1: commpute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    # r = (target - coords).view(B, N, -1, 1)

    # 2D-dimensional residuals
    r = (target - coords).reshape(B, N, -1)[..., None]
    w = .001 * (valid * weight).reshape(B, N, -1)[..., None]

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(-2,-1)
    wJjT = (w * Jj).transpose(-2,-1)

    Jz = Jz.reshape(B, N, ht*wd, -1)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)
    # i is the frame pose index (the source frame)
    Ei = (wJiT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)
    Ej = (wJjT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)

    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)
    wk = torch.sum(w*r*Jz, dim=-1)
    Ck = torch.sum(w*Jz*Jz, dim=-1)

    kx, kk = torch.unique(ii, return_inverse=True)
    M = kx.shape[0]

    # only optimize keyframe poses
    P = P // rig - fixedp
    ii = ii // rig - fixedp
    jj = jj // rig - fixedp
    # different position
    H = safe_scatter_add_mat(Hii, ii, ii, P, P) + \
        safe_scatter_add_mat(Hij, ii, jj, P, P) + \
        safe_scatter_add_mat(Hji, jj, ii, P, P) + \
        safe_scatter_add_mat(Hjj, jj, jj, P, P)
    # p controls the optimized poses
    E = safe_scatter_add_mat(Ei, ii, kk, P, M) + \
        safe_scatter_add_mat(Ej, jj, kk, P, M)

    v = safe_scatter_add_vec(vi, ii, P) + \
        safe_scatter_add_vec(vj, jj, P)

    C = safe_scatter_add_vec(Ck, kk, M)
    w = safe_scatter_add_vec(wk, kk, M)

    C = C + eta.view(*C.shape) + 1e-7

    H = H.view(B, P, P, D, D)
    E = E.view(B, P, M, D, ht*wd)

    ### 3: solve the system ###
    dx, dz = schur_solve(H, E, C, v, w)

    ### 4: apply retraction ###
    poses = pose_retr(poses, dx, torch.arange(P) + fixedp)
    disps = disp_retr(disps, dz.view(B,-1,ht,wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.0)

    return poses, disps

def MultiCamBACompact(target, weight, eta, poses, disps, intrinsics, ii, jj, t0_0, t0_1, cam_num=2, buffer_size=512,
                      prior_disps=None, prior_weight=0.005):
    """ Multi-Camera Bundle Adjustment (compact implementation)

    Args:
        prior_disps: Prior depth maps for regularization (same shape as disps), can be None
        prior_weight: Weight for depth prior regularization term (default: 0.005)
    """

    def safe_scatter_add_mat_multi_H_sparse(A, ii, jj, opt_frames, cam_num, buffer_size):
        v_i = torch.zeros_like(ii, dtype=torch.bool)
        v_j = torch.zeros_like(jj, dtype=torch.bool)
        M = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            # also, apply across frames
            v_i = v_i | ((ii >= t0) & (ii < t1))
            v_j = v_j | ((jj >= t0) & (jj < t1))
            M += t1 - t0
        v = v_i & v_j
        A_masked = A.clone()
        A_masked[:, ~v] = 0
        # ii,jj -> back to optimizable index
        masked_ii = ii.clone()
        masked_jj = jj.clone()
        offset = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            mask_i = ((t0 <= masked_ii) & (masked_ii < t1))
            masked_ii[mask_i] = masked_ii[mask_i] - t0 + offset
            mask_j = ((t0 <= masked_jj) & (masked_jj < t1))
            masked_jj[mask_j] = masked_jj[mask_j] - t0 + offset
            offset += t1 - t0
        return scatter_sum(A_masked[:,v], masked_ii[v]*M + masked_jj[v], dim=1, dim_size=M*M)

    def safe_scatter_add_mat_multi_E_sparse(A, ii, jj, opt_frames, cam_num, buffer_size, m):
        v = torch.zeros_like(ii, dtype=torch.bool)
        M = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            v = v | ((ii >= t0) & (ii < t1))
            M += t1 - t0

        masked_ii = ii.clone()
        offset = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            mask_i = ((t0 <= masked_ii) & (masked_ii < t1))
            masked_ii[mask_i] = masked_ii[mask_i] - t0 + offset
            offset += t1 - t0

        A_masked = A.clone()
        return scatter_sum(A_masked[:, v], masked_ii[v]*m + jj[v], dim=1, dim_size=M*m)

    def safe_scatter_add_vec_multi_v_sparse(b, ii, opt_frames, cam_num, buffer_size):
        v = torch.zeros_like(ii, dtype=torch.bool)
        M = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            v = v | ((ii >= t0) & (ii < t1))
            M += t1 - t0

        masked_ii = ii.clone()
        offset = 0
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            mask_i = ((t0 <= masked_ii) & (masked_ii < t1))
            masked_ii[mask_i] = masked_ii[mask_i] - t0 + offset
            offset += t1 - t0

        return scatter_sum(b[:, v], masked_ii[v], dim=1, dim_size=M)

    def pose_retr_sparse(poses, dx, opt_frames, cam_num, buffer_size):
        # make range combination across all cameras
        ii_list = []
        for cam_id in range(cam_num):
            t0, t1 = opt_frames[cam_id]
            ii_list.append(torch.arange(t0, t1))
        ii = torch.cat(ii_list, dim=0)
        ii = ii.to(device=dx.device)
        # ii is the original index of dx in poses
        return poses.retr(scatter_sum(dx, ii, dim=1, dim_size=poses.shape[1]))

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    ### From the input ii,jj to get the optimized range; for each camera, fix at least one camera pose
    i_division = ii // buffer_size
    j_division = jj // buffer_size
    i_mod = ii % buffer_size
    j_mod = jj % buffer_size

    # Traverse camera divisions to collect minimum optimized frame index for each camera
    opt_frames = []
    for cam_id in range(cam_num):
        ii_select = ii[i_division == cam_id]
        jj_select = jj[j_division == cam_id]
        min_frame = min(ii_select.min().item(), jj_select.min().item()) + 1
        max_frame = max(ii_select.max().item(), jj_select.max().item()) + 1
        if t0_0 is not None:
            min_frame = max(min_frame, t0_0 + cam_id * buffer_size)
        if t0_1 is not None:
            max_frame = min(max_frame, t0_1 + cam_id * buffer_size)
        opt_frames.append((min_frame, max_frame))

    ### 1: compute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).reshape(B, N, -1)[..., None]
    w = .001 * (valid * weight).reshape(B, N, -1)[..., None]

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(-2, -1)
    wJjT = (w * Jj).transpose(-2, -1)

    Jz = Jz.reshape(B, N, ht*wd, -1)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)

    Ei = (wJiT.view(B, N, D, ht*wd, -1) * Jz[:, :, None]).sum(dim=-1)
    Ej = (wJjT.view(B, N, D, ht*wd, -1) * Jz[:, :, None]).sum(dim=-1)

    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)
    wk = torch.sum(w*r*Jz, dim=-1)
    Ck = torch.sum(w*Jz*Jz, dim=-1)

    # kk is the index of kx in the ii
    kx, kk = torch.unique(ii, return_inverse=True)
    M = kx.shape[0]
    H = safe_scatter_add_mat_multi_H_sparse(Hii, ii, ii, opt_frames, cam_num, buffer_size) + \
        safe_scatter_add_mat_multi_H_sparse(Hij, ii, jj, opt_frames, cam_num, buffer_size) + \
        safe_scatter_add_mat_multi_H_sparse(Hji, jj, ii, opt_frames, cam_num, buffer_size) + \
        safe_scatter_add_mat_multi_H_sparse(Hjj, jj, jj, opt_frames, cam_num, buffer_size)

    # p controls the optimized poses; ii will control the optimized position
    E = safe_scatter_add_mat_multi_E_sparse(Ei, ii, kk, opt_frames, cam_num, buffer_size, M) + \
        safe_scatter_add_mat_multi_E_sparse(Ej, jj, kk, opt_frames, cam_num, buffer_size, M)

    v = safe_scatter_add_vec_multi_v_sparse(vi, ii, opt_frames, cam_num, buffer_size) + \
        safe_scatter_add_vec_multi_v_sparse(vj, jj, opt_frames, cam_num, buffer_size)

    # C is related to disps.
    C = safe_scatter_add_vec_multi(Ck, kk, M)
    w = safe_scatter_add_vec_multi(wk, kk, M)

    ### Add depth prior regularization if provided ###
    if prior_disps is not None:
        # Extract priors for keyframes in kx and flatten to [B, M, ht*wd]
        prior_flat = prior_disps[:, kx].reshape(B, M, ht*wd)
        current_flat = disps[:, kx].reshape(B, M, ht*wd)

        # Handle prior_weight (can be scalar or tensor)
        if isinstance(prior_weight, (int, float)):
            lambda_reg = prior_weight
        else:
            # Extract for keyframes and flatten
            lambda_reg = prior_weight[:, kx].reshape(B, M, ht*wd)

        # Regularization: (C + lambda)*dz = w + lambda*(prior - current)
        C = C + lambda_reg
        w = w + lambda_reg * (prior_flat - current_flat)

    else:
        # No prior: just reshape for consistency
        C = C
        w = w

    C = C + eta.view(*C.shape) + 1e-7

    N_opt_pose=0
    for frames in opt_frames:
        N_opt_pose = N_opt_pose + (frames[1] - frames[0])
    H = H.view(B, N_opt_pose, N_opt_pose, D, D)
    E = E.view(B, N_opt_pose, M, D, ht*wd)

    if torch.isnan(H).any():
        print("H has nan")
    if torch.isnan(E).any():
        print("E has nan")
    if torch.isnan(v).any():
        print("v has nan")
    if torch.isnan(w).any():
        print("w has nan")
    ### 3: solve the system ###
    dx, dz = schur_solve(H, E, C, v, w)
    # check if dx, dz are valid
    assert not torch.isnan(dx).any()
    assert not torch.isnan(dz).any()

    ### 4: apply retraction ###
    poses = pose_retr_sparse(poses, dx, opt_frames, cam_num, buffer_size)
    disps = disp_retr(disps, dz.view(B,-1,ht,wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.0)

    return poses, disps

def MultiCamBA(target, weight, eta, poses, disps, intrinsics, ii, jj,
               t0_0, t0_1, t1_0, t1_1, cam_num=2, buffer_size=512, fixedp=1, rig=1):
    """ Multi-Camera Bundle Adjustment

    Args:
        target, weight, eta, poses, disps, intrinsics: standard BA inputs
        ii, jj: frame pair indices (can include inter-camera connections)
        t0_0, t0_1: optimization range for camera 0
        t1_0, t1_1: optimization range for camera 1
        cam_num: number of cameras (assumed to be 2)
        buffer_size: frames per camera in poses/disps tensors
        fixedp, rig: pose optimization parameters
    """
    def safe_scatter_add_mat_multi_H(A, ii, jj, t0_0, t0_1, t1_0, t1_1, n, m):
    # create v that is ii,jj in [t0_0, t0_1) or [t1_0, t1_1)
        v = (((ii >= t0_0) & (ii < t0_1)) | ((ii >= t1_0) & (ii < t1_1))) & (((jj >= t0_0) & (jj < t0_1)) | ((jj >= t1_0) & (jj < t1_1)))
        A_masked = A.clone()
        A_masked[:, ~v] = 0
        return scatter_sum(A_masked[:], ii*m + jj, dim=1, dim_size=n*m)

    def safe_scatter_add_vec_multi_v(b, ii, t0_0, t0_1, t1_0, t1_1, n):
        v = (((ii >= t0_0) & (ii < t0_1)) | ((ii >= t1_0) & (ii < t1_1)))
        b_masked = b.clone()
        b_masked[:, ~v] = 0
        return scatter_sum(b_masked[:], ii, dim=1, dim_size=n)

    # m:1024; n:16
    def safe_scatter_add_mat_multi_E(A, ii, jj, t0_0, t0_1, t1_0, t1_1, n, m):
        v_p = (((ii >= t0_0) & (ii < t0_1)) | ((ii >= t1_0) & (ii < t1_1)))
        # TODO: camera2 should also have fixed frames
        v_f = (jj >= 0) & (jj < n)
        A_masked = A.clone()
        A_masked[:, ~v_p | ~v_f] = 0
        return scatter_sum(A_masked[:], ii*m + jj, dim=1, dim_size=n*m)

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    # Total frames to optimize: cam0_frames + cam1_frames
    cam0_frames = t0_1 - t0_0
    cam1_frames = t1_1 - t1_0
    total_frames = cam0_frames + cam1_frames

    ### 1: compute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).reshape(B, N, -1)[..., None]
    w = .001 * (valid * weight).reshape(B, N, -1)[..., None]

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(-2, -1)
    wJjT = (w * Jj).transpose(-2, -1)

    Jz = Jz.reshape(B, N, ht*wd, -1)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)

    Ei = (wJiT.view(B, N, D, ht*wd, -1) * Jz[:, :, None]).sum(dim=-1)
    Ej = (wJjT.view(B, N, D, ht*wd, -1) * Jz[:, :, None]).sum(dim=-1)

    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)
    wk = torch.sum(w*r*Jz, dim=-1)
    Ck = torch.sum(w*Jz*Jz, dim=-1)

    # kk is the index of kx in the ii
    kx, kk = torch.unique(ii, return_inverse=True)
    M = kx.shape[0]

    # TODO: too dense, make it sparser.
    H = safe_scatter_add_mat_multi_H(Hii, ii, ii, t0_0, t0_1, t1_0, t1_1, P, P) + \
        safe_scatter_add_mat_multi_H(Hij, ii, jj, t0_0, t0_1, t1_0, t1_1, P, P) + \
        safe_scatter_add_mat_multi_H(Hji, jj, ii, t0_0, t0_1, t1_0, t1_1, P, P) + \
        safe_scatter_add_mat_multi_H(Hjj, jj, jj, t0_0, t0_1, t1_0, t1_1, P, P)

    # p controls the optimized poses; ii will control the optimized position
    E = safe_scatter_add_mat_multi_E(Ei, ii, kk, t0_0, t0_1, t1_0, t1_1, P, M) + \
        safe_scatter_add_mat_multi_E(Ej, jj, kk, t0_0, t0_1, t1_0, t1_1, P, M)

    v = safe_scatter_add_vec_multi_v(vi, ii, t0_0, t0_1, t1_0, t1_1, P) + \
        safe_scatter_add_vec_multi_v(vj, jj, t0_0, t0_1, t1_0, t1_1, P)

    # C is related to disps.
    C = safe_scatter_add_vec_multi(Ck, kk, M)
    w = safe_scatter_add_vec_multi(wk, kk, M)

    C = C + eta.view(*C.shape) + 1e-7

    H = H.view(B, P, P, D, D)
    E = E.view(B, P, M, D, ht*wd)

    ### 3: solve the system ###
    dx, dz = schur_solve(H, E, C, v, w)

    ### 4: apply retraction ###
    poses = pose_retr(poses, dx, torch.arange(P))
    disps = disp_retr(disps, dz.view(B,-1,ht,wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.0)

    return poses, disps

def MoBA(target, weight, eta, poses, disps, intrinsics, ii, jj, fixedp=1, rig=1):
    """ Motion only bundle adjustment """

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    ### 1: commpute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).view(B, N, -1, 1)
    w = .001 * (valid * weight).view(B, N, -1, 1)

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(2,3)
    wJjT = (w * Jj).transpose(2,3)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)

    # only optimize keyframe poses
    P = P // rig - fixedp
    ii = ii // rig - fixedp
    jj = jj // rig - fixedp

    H = safe_scatter_add_mat(Hii, ii, ii, P, P) + \
        safe_scatter_add_mat(Hij, ii, jj, P, P) + \
        safe_scatter_add_mat(Hji, jj, ii, P, P) + \
        safe_scatter_add_mat(Hjj, jj, jj, P, P)

    v = safe_scatter_add_vec(vi, ii, P) + \
        safe_scatter_add_vec(vj, jj, P)

    H = H.view(B, P, P, D, D)

    ### 3: solve the system ###
    dx = block_solve(H, v)

    ### 4: apply retraction ###
    poses = pose_retr(poses, dx, torch.arange(P) + fixedp)
    return poses


def StructureBA(target, weight, eta, poses, disps, intrinsics, ii, jj, t0=0, rig=1):
    """ Structure only bundle adjustment - fix poses, optimize disps """

    B, P, ht, wd = disps.shape
    N = ii.shape[0]

    ### 1: compute jacobians and residuals ###
    coords, valid, (_, _, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).view(B, N, -1, 1)
    w = .001 * (valid * weight).view(B, N, -1, 1)

    ### 2: construct linear system (structure block only) ###
    Jz = Jz.reshape(B, N, ht*wd, -1)

    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)
    wk = torch.sum(w*r*Jz, dim=-1)
    Ck = torch.sum(w*Jz*Jz, dim=-1)

    # keyframe selection - only optimize disparities in optimization window
    kx, kk = torch.unique(ii, return_inverse=True)

    # apply windowing: only optimize keyframes >= t0 (like poses in full BA)
    valid_keyframes = kx >= t0
    if valid_keyframes.any():
        kx_opt = kx[valid_keyframes]
        # remap kk indices to filtered keyframes
        kk_opt = torch.full_like(kk, -1)
        for new_idx, old_kx in enumerate(kx_opt):
            kk_opt[kk == torch.where(kx == old_kx)[0][0]] = new_idx

        M = len(kx_opt)
        C = safe_scatter_add_vec(Ck, kk_opt, M)
        w_rhs = safe_scatter_add_vec(wk, kk_opt, M)
        kx = kx_opt
    else:
        M = kx.shape[0]
        C = safe_scatter_add_vec(Ck, kk, M)
        w_rhs = safe_scatter_add_vec(wk, kk, M)

    C = C + eta.view(*C.shape) + 1e-7

    ### 3: solve diagonal system (poses fixed, so no coupling) ###
    dz = w_rhs / C

    ### 4: apply disparity retraction only ###
    disps = disp_retr(disps, dz.view(B,-1,ht,wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.0)

    return disps


def StructureBAWithPrior(target, weight, eta, poses, disps, intrinsics, ii, jj,
                         prior_disps, prior_weight=0.005, t0=0, rig=1):

    B, P, ht, wd = disps.shape
    N = ii.shape[0]

    ### 1: compute jacobians and residuals ###
    coords, valid, (_, _, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).view(B, N, -1, 1)
    w = .001 * (valid * weight).view(B, N, -1, 1)

    ### 2: construct linear system (structure block only) ###
    Jz = Jz.reshape(B, N, ht*wd, -1)
    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)

    wk = torch.sum(w*r*Jz, dim=-1)  # [B, N, ht*wd]
    Ck = torch.sum(w*Jz*Jz, dim=-1) # [B, N, ht*wd]

    # Keyframe selection
    kx, kk = torch.unique(ii, return_inverse=True)

    # --- WINDOWING LOGIC ---
    valid_keyframes = kx >= t0

    if not valid_keyframes.any():
        # Edge case: No frames to optimize (window is beyond last frame)
        return disps

    # Filter to active window
    kx_opt = kx[valid_keyframes]
    M = len(kx_opt)

    # Create mapping: Old Keyframe Index -> New Optimization Index (0..M-1)
    mapper = torch.full((len(kx),), -1, device=ii.device, dtype=torch.long)
    mapper[valid_keyframes] = torch.arange(M, device=ii.device)

    # Remap observations
    kk_opt = mapper[kk]

    # CRITICAL: Filter out observations pointing to frozen frames (-1)
    valid_obs = kk_opt != -1

    # Scatter only valid observations to build the system
    C = safe_scatter_add_vec(Ck[:, valid_obs], kk_opt[valid_obs], M)
    w_rhs = safe_scatter_add_vec(wk[:, valid_obs], kk_opt[valid_obs], M)

    # Update kx to point to the active set for subsequent lookups
    kx = kx_opt

    ### 3: add depth prior regularization ###

    # Now that M and kx are finalized, we extract the priors
    # Reshape to (B, M*ht*wd) to ensure safe broadcasting in the solver
    prior_flat = prior_disps[:, kx].reshape(B, -1)
    current_flat = disps[:, kx].reshape(B, -1)

    C = C.reshape(B, -1)
    w_rhs = w_rhs.reshape(B, -1)

    # Handle prior_weight
    if isinstance(prior_weight, (int, float)):
        lambda_reg = prior_weight
    else:
        # Extract for optimized keyframes and flatten
        lambda_reg = prior_weight[:, kx].reshape(B, -1)

    # Regularization Equation: (C + lambda)*dz = w_rhs + lambda*(prior - current)
    C = C + lambda_reg
    w_rhs = w_rhs + lambda_reg * (prior_flat - current_flat)

    # Add damping (eta)
    # C = C + eta[:, kx].reshape(B, -1) + 1e-7
    C = C + eta.view(*C.shape) + 1e-7

    assert torch.isfinite(C).all()
    assert torch.isfinite(w_rhs).all()
    ### 4: solve diagonal system ###
    dz = w_rhs / C  # [B, M*ht*wd]

    ### 5: apply disparity retraction ###
    # View dz back to [B, M, ht, wd] for the retraction function
    disps = disp_retr(disps, dz.view(B, -1, ht, wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.0)

    return disps

