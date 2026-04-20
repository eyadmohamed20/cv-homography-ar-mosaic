import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Getting Correspondences

def get_correspondences(img1, img2, ratio_thresh=0.75, n_matches=50):
    # Convert to grayscale for SIFT if needed
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # Brute-force KNN matcher, k=2
    bf      = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = [m for m, n in matches if m.distance < ratio_thresh * n.distance]

    # Sort by descriptor distance and keep best n_matches
    good = sorted(good, key=lambda x: x.distance)[:n_matches]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])  # (N,2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])  # (N,2)

    return pts1, pts2, kp1, kp2, good


def plot_correspondences(img1, img2, kp1, kp2, good_matches, save_path=None):
    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, good_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    plt.figure(figsize=(18, 6))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f'SIFT Correspondences — {len(good_matches)} matches', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved correspondence plot → {save_path}")
    plt.show()



# Custom Homography 


def compute_homography(pts_src, pts_dst):
    """
    Compute the 3×3 homography H such that  pts_dst ≈ H @ pts_src  (in
    homogeneous coordinates), using the Direct Linear Transform (DLT).

    For each correspondence  (x,y) → (x',y') :
        x' = (h1·x + h2·y + h3) / (h7·x + h8·y + 1)
        y' = (h4·x + h5·y + h6) / (h7·x + h8·y + 1)

    Rearranging gives two linear equations per point (H₃₃ = 1 fixed):
        [x  y  1  0  0  0  -x·x'  -y·x'] · h = x'
        [0  0  0  x  y  1  -x·y'  -y·y'] · h = y'

    Stacking all n pairs gives  A (2n×8) · h (8,) = b (2n,)  solved via
    least squares.

    Args:
        pts_src : (N,2) source points
        pts_dst : (N,2) destination points   (N ≥ 4)

    Returns:
        H : (3,3) homography matrix (float64)
    """
    assert len(pts_src) >= 4, "At least 4 correspondences are required."
    n = len(pts_src)

    A = np.zeros((2 * n, 8), dtype=np.float64)
    b = np.zeros(2 * n,       dtype=np.float64)

    for i in range(n):
        x,  y  = pts_src[i]
        xp, yp = pts_dst[i]

        # Equation for x'
        A[2*i]     = [x, y, 1,  0, 0, 0,  -x*xp,  -y*xp]
        b[2*i]     = xp

        # Equation for y'
        A[2*i + 1] = [0, 0, 0,  x, y, 1,  -x*yp,  -y*yp]
        b[2*i + 1] = yp

    # Least-squares solution
    h, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    # Append H₃₃ = 1 and reshape
    H = np.append(h, 1.0).reshape(3, 3)
    return H


def compute_homography_ransac(pts_src, pts_dst, num_iter=2000, threshold=4.0):
    n = len(pts_src)
    assert n >= 4, "Need at least 4 correspondences."
    best_H       = None
    best_inliers = []

    for _ in range(num_iter):
        idx  = np.random.choice(n, 4, replace=False)
        H_cand = compute_homography(pts_src[idx], pts_dst[idx])

        # Reproject all source points and measure error
        pts_h   = np.hstack([pts_src, np.ones((n, 1))]).T   # (3,N)
        proj    = H_cand @ pts_h                              # (3,N)
        proj   /= proj[2]
        errs    = np.hypot(proj[0] - pts_dst[:, 0],
                           proj[1] - pts_dst[:, 1])
        inliers = np.where(errs < threshold)[0].tolist()

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_H       = H_cand

    # Recompute H from all inliers for higher accuracy
    if len(best_inliers) >= 4:
        best_H = compute_homography(pts_src[best_inliers], pts_dst[best_inliers])

    print(f"  RANSAC: {len(best_inliers)}/{n} inliers after {num_iter} iterations.")
    return best_H, best_inliers


def verify_homography(H, pts_src, pts_dst, label="Custom H"):
    errors = []
    for (x, y), (xp_gt, yp_gt) in zip(pts_src, pts_dst):
        p      = H @ np.array([x, y, 1.0])
        p     /= p[2]
        errors.append(np.hypot(p[0] - xp_gt, p[1] - yp_gt))
    errors = np.array(errors)
    print(f"[{label}]  mean reproj. error = {errors.mean():.4f} px  |  "
          f"max = {errors.max():.4f} px")
    return errors


# Forward Warp  

def forward_warp(src, H, output_shape=None):
    h_src, w_src = src.shape[:2]
    is_color      = src.ndim == 3

    # --- Compute canvas bounds by projecting the four corners ----------------
    corners = np.array([[0,       0,       1],
                        [w_src-1, 0,       1],
                        [0,       h_src-1, 1],
                        [w_src-1, h_src-1, 1]], dtype=float).T   # (3,4)
    mapped  = H @ corners
    mapped /= mapped[2]

    if output_shape is None:
        x_min = int(np.floor(mapped[0].min()))
        x_max = int(np.ceil (mapped[0].max()))
        y_min = int(np.floor(mapped[1].min()))
        y_max = int(np.ceil (mapped[1].max()))
        out_h = y_max - y_min + 1
        out_w = x_max - x_min + 1
        tx, ty = -x_min, -y_min
    else:
        out_h, out_w = output_shape
        tx, ty = 0, 0

    # --- Vectorised forward mapping ------------------------------------------
    ys, xs   = np.meshgrid(np.arange(h_src), np.arange(w_src), indexing='ij')
    pts_flat = np.stack([xs.ravel(), ys.ravel(),
                         np.ones(h_src * w_src)], axis=0).astype(float)

    dst_pts  = H @ pts_flat
    dst_pts /= dst_pts[2]

    xd = np.round(dst_pts[0] + tx).astype(int)
    yd = np.round(dst_pts[1] + ty).astype(int)

    valid = (xd >= 0) & (xd < out_w) & (yd >= 0) & (yd < out_h)

    xs_v  = xs.ravel()[valid]
    ys_v  = ys.ravel()[valid]
    xd_v  = xd[valid]
    yd_v  = yd[valid]

    # Accumulate
    channels = src.shape[2] if is_color else 1
    acc   = np.zeros((out_h, out_w, channels), dtype=np.float64)
    count = np.zeros((out_h, out_w, 1),        dtype=np.float64)

    src_c = src[:, :, :] if is_color else src[:, :, np.newaxis]
    for c in range(channels):
        np.add.at(acc[:, :, c], (yd_v, xd_v), src_c[:, :, c][ys_v, xs_v])
    np.add.at(count[:, :, 0], (yd_v, xd_v), 1)

    # Average multi-hit pixels
    mask = (count[:, :, 0] > 0)
    for c in range(channels):
        acc[:, :, c][mask] /= count[:, :, 0][mask]

    dst = acc[:, :, 0] if not is_color else acc
    return dst.astype(np.uint8), (tx, ty)


#  Bilinear Interpolation helper


def bilinear_interpolate(src, x, y):
    h, w = src.shape[:2]

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y1, 0, h - 1)

    # Fractional displacements
    dx = (x - np.floor(x)).astype(float)  # column fraction  [0,1)
    dy = (y - np.floor(y)).astype(float)  # row    fraction  [0,1)

    # Four neighbour pixels
    Ia = src[y0, x0]  # top-left
    Ib = src[y1, x0]  # bottom-left
    Ic = src[y0, x1]  # top-right
    Id = src[y1, x1]  # bottom-right

    # Bilinear weights — broadcast over colour channels if present
    if src.ndim == 3:
        dx = dx[:, np.newaxis]
        dy = dy[:, np.newaxis]

    wa = (1 - dx) * (1 - dy)
    wb = (1 - dx) *      dy
    wc =      dx  * (1 - dy)
    wd =      dx  *      dy

    return wa * Ia + wb * Ib + wc * Ic + wd * Id

#  Inverse Warp with bilinear interpolation 

def inverse_warp(src, H, output_shape):
    out_h, out_w = output_shape
    H_inv        = np.linalg.inv(H)

    # Grid of every destination pixel
    yd, xd = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing='ij')
    ones   = np.ones_like(xd)

    dst_pts  = np.stack([xd.ravel(), yd.ravel(), ones.ravel()], axis=0).astype(float)

    # Map back to source coordinates
    src_pts  = H_inv @ dst_pts
    src_pts /= src_pts[2]          # normalise homogeneous coords

    xs = src_pts[0]                # source column coordinates
    ys = src_pts[1]                # source row    coordinates

    h_src, w_src = src.shape[:2]
    is_color      = src.ndim == 3
    channels      = src.shape[2] if is_color else 1

    # Mask of destination pixels whose source lands inside the source image
    valid = (xs >= 0) & (xs < w_src - 1) & (ys >= 0) & (ys < h_src - 1)

    dst_flat = np.zeros((out_h * out_w, channels), dtype=np.float64)

    if valid.any():
        src_f = src.astype(np.float64)
        if not is_color:
            src_f = src_f[:, :, np.newaxis]
        interp               = bilinear_interpolate(src_f, xs[valid], ys[valid])
        if interp.ndim == 1:
            interp = interp[:, np.newaxis]
        dst_flat[valid]      = interp

    dst = dst_flat.reshape(out_h, out_w, channels)
    if not is_color:
        dst = dst[:, :, 0]
    return dst.astype(np.uint8)

# Canvas computation and final mosaic assembly

def compute_canvas_params(shape1, shape2, H):
    h1, w1 = shape1[:2]
    h2, w2 = shape2[:2]

    # Project img1 corners through H into img2 frame
    corners1 = np.array([[0,      0,      1],
                          [w1-1,  0,      1],
                          [0,     h1-1,   1],
                          [w1-1,  h1-1,   1]], dtype=float).T
    proj1    = H @ corners1
    proj1   /= proj1[2]

    # img2 corners stay at their own pixel coordinates
    corners2_x = np.array([0, w2-1, 0,    w2-1], dtype=float)
    corners2_y = np.array([0, 0,    h2-1, h2-1], dtype=float)

    all_x = np.concatenate([proj1[0], corners2_x])
    all_y = np.concatenate([proj1[1], corners2_y])

    x_min, x_max = int(np.floor(all_x.min())), int(np.ceil(all_x.max()))
    y_min, y_max = int(np.floor(all_y.min())), int(np.ceil(all_y.max()))

    tx = max(0, -x_min)   # shift needed so x_min maps to 0
    ty = max(0, -y_min)   # shift needed so y_min maps to 0

    canvas_w = x_max + tx + 1
    canvas_h = y_max + ty + 1

    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0,  1]], dtype=float)

    return (canvas_h, canvas_w), T, (tx, ty)


def create_mosaic(img1, img2, H):
    canvas_shape, T, (tx, ty) = compute_canvas_params(img1.shape, img2.shape, H)
    canvas_h, canvas_w = canvas_shape

    print(f"  Canvas size      : {canvas_w} × {canvas_h}  (W × H)")
    print(f"  Translation (tx,ty) = ({tx}, {ty})")

    # H that maps img1 directly into canvas coordinates
    H_canvas = T @ H

    # --- Step 1: inverse-warp img1 onto canvas ---
    warped1 = inverse_warp(img1, H_canvas, canvas_shape)

    # --- Step 2: create canvas, place warped img1 ---
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    if warped1.ndim == 2:
        warped1 = cv2.cvtColor(warped1, cv2.COLOR_GRAY2BGR)
    mask1 = np.any(warped1 > 0, axis=2)
    canvas[mask1] = warped1[mask1]

    # --- Step 3: place img2 at translated position (overwrites overlap) ---
    h2, w2 = img2.shape[:2]
    y0, y1 = ty, ty + h2
    x0, x1 = tx, tx + w2

    img2_bgr = img2 if img2.ndim == 3 else cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    canvas[y0:y1, x0:x1] = img2_bgr

    return canvas

# 3-Image Stitching

def stitch_three(img1, img2, img3, ratio_thresh=0.75, n_matches=50):
    
    # ── Step 1: H12 and mosaic12 ─────────────────────────────────────────────
    print("─── Step 1: stitching img1 + img2 ─────────────────────")
    pts1, pts2, kp1, kp2, _ = get_correspondences(img1, img2, ratio_thresh, n_matches)
    H12, inl12 = compute_homography_ransac(pts1, pts2)
    verify_homography(H12, pts1[inl12], pts2[inl12], label="H12")

    H12_inv = np.linalg.inv(H12)          # img2 → img1
    mosaic12 = create_mosaic(img2, img1, H12_inv)   # img1 is fixed reference

    # Remember the canvas translation T12 that was applied so we can chain it
    _, T12, _ = compute_canvas_params(img2.shape, img1.shape, H12_inv)

    # ── Step 2: H23 from ORIGINAL img2 & img3 ────────────────────────────────
    print("\n─── Step 2: computing H23 from original img2 & img3 ───")
    pts2b, pts3, kp2b, kp3, _ = get_correspondences(img2, img3, ratio_thresh, n_matches)
    H23, inl23 = compute_homography_ransac(pts2b, pts3)
    verify_homography(H23, pts2b[inl23], pts3[inl23], label="H23")

    H23_inv = np.linalg.inv(H23)          # img3 → img2

    # ── Step 3: chain  img3 → img2 → img1 → mosaic12-canvas ─────────────────
    # H_chain maps img3 directly into mosaic12's canvas coordinate frame
    H_chain = T12 @ H12_inv @ H23_inv     # img3 → mosaic12-canvas

    # Compute the full output canvas that fits both mosaic12 and warped img3
    canvas_shape, T_out, (tx_out, ty_out) = compute_canvas_params(
        img3.shape, mosaic12.shape, H_chain)
    canvas_h, canvas_w = canvas_shape

    # Warp img3 onto the output canvas
    H_img3_canvas = T_out @ H_chain
    warped3 = inverse_warp(img3, H_img3_canvas, canvas_shape)

    # Assemble: img3 first (background), then mosaic12 on top (overwrites overlap)
    final_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    mask3 = np.any(warped3 > 0, axis=2)
    final_canvas[mask3] = warped3[mask3]

    h_m, w_m = mosaic12.shape[:2]
    y0, y1 = ty_out, ty_out + h_m
    x0, x1 = tx_out, tx_out + w_m
    final_canvas[y0:y1, x0:x1] = mosaic12   # mosaic12 overwrites the overlap

    return mosaic12, final_canvas

# Main pipeline

def run_part2(img1_path, img2_path, img3_path=None,
              ratio_thresh=0.7, n_matches=50, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    assert img1 is not None, f"Cannot load {img1_path}"
    assert img2 is not None, f"Cannot load {img2_path}"

    print("=" * 60)
    print("PART 2 — IMAGE MOSAICS")
    print("=" * 60)

    # ── 2.1  Correspondences + Homography ────────────────────────────────────
    print("\n[2.1] Finding SIFT correspondences...")
    pts1, pts2, kp1, kp2, good = get_correspondences(img1, img2, ratio_thresh, n_matches)
    print(f"      Found {len(good)} correspondences after ratio test + top-{n_matches} selection.")

    # Compute RANSAC homography FIRST so we can plot only inliers
    print("\n[2.1] Computing homography (custom DLT + RANSAC)...")
    H, inliers = compute_homography_ransac(pts1, pts2)
    print("      H (img1→img2) =")
    print("      " + str(H).replace("\n", "\n      "))

    # Plot only the RANSAC-verified inlier matches (removes outlier lines)
    plot_correspondences(img1, img2, kp1, kp2, [good[i] for i in inliers],
                         save_path=os.path.join(out_dir, "correspondences.png"))

    print("\n      Reprojection verification (inliers only):")
    verify_homography(H, pts1[inliers], pts2[inliers], label="Custom H (DLT+RANSAC)")

    # Optional: compare with OpenCV (verification only — NOT used in pipeline)
    H_cv2, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC)
    print("\n      OpenCV findHomography (for verification only):")
    print("      " + str(H_cv2).replace("\n", "\n      "))
    verify_homography(H_cv2, pts1, pts2, label="OpenCV H")

    # ── 2.2  Forward Warp (required, even though inverse warp is used) ────────
    print("\n[2.2] Running forward warp (required by assignment)...")
    fwd, _ = forward_warp(img1, H)
    fwd_path = os.path.join(out_dir, "forward_warp.png")
    cv2.imwrite(fwd_path, fwd)
    print(f"      Saved → {fwd_path}")

    # ── 2.3  Create Mosaic (inverse warp) ────────────────────────────────────
    print("\n[2.3] Building mosaic (inverse warp + bilinear interpolation)...")
    H_inv = np.linalg.inv(H)          # img2 → img1
    mosaic = create_mosaic(img2, img1, H_inv)
    mosaic_path = os.path.join(out_dir, "mosaic_2images.png")
    cv2.imwrite(mosaic_path, mosaic)
    print(f"      Saved → {mosaic_path}")

    # ── Display ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    axes[0].imshow(cv2.cvtColor(img1,   cv2.COLOR_BGR2RGB)); axes[0].set_title("Image 1")
    axes[1].imshow(cv2.cvtColor(img2,   cv2.COLOR_BGR2RGB)); axes[1].set_title("Image 2")
    axes[2].imshow(cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB)); axes[2].set_title("Mosaic (2 images)")
    for ax in axes: ax.axis('off')
    plt.suptitle("Part 2 — Image Mosaic", fontsize=15, fontweight='bold')
    plt.tight_layout()
    disp_path = os.path.join(out_dir, "mosaic_display.png")
    plt.savefig(disp_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"      Saved → {disp_path}")

    # ── Bonus: 3-image stitching ─────────────────────────────────────────────
    if img3_path:
        img3 = cv2.imread(img3_path)
        assert img3 is not None, f"Cannot load {img3_path}"
        print("\n" + "=" * 60)
        print("3-IMAGE STITCHING")
        print("=" * 60)
        mosaic12, final = stitch_three(img1, img2, img3, ratio_thresh, n_matches)

        m12_path  = os.path.join(out_dir, "mosaic_step1_12.png")
        fin_path  = os.path.join(out_dir, "mosaic_3images.png")
        cv2.imwrite(m12_path, mosaic12)
        cv2.imwrite(fin_path, final)
        print(f"\n      Intermediate mosaic saved → {m12_path}")
        print(f"      Final 3-image mosaic saved → {fin_path}")

        fig2, axes2 = plt.subplots(1, 2, figsize=(18, 6))
        axes2[0].imshow(cv2.cvtColor(mosaic12, cv2.COLOR_BGR2RGB)); axes2[0].set_title("Mosaic (img1+img2)")
        axes2[1].imshow(cv2.cvtColor(final,    cv2.COLOR_BGR2RGB)); axes2[1].set_title("Final (img1+img2+img3)")
        for ax in axes2: ax.axis('off')
        plt.suptitle("3-Image Stitching", fontsize=15, fontweight='bold')
        plt.tight_layout()
        b_path = os.path.join(out_dir, "bonus_display.png")
        plt.savefig(b_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"      Saved → {b_path}")

    print("\n✓ Done.")
    return mosaic

# Entry point
if __name__ == "__main__":
   
    if len(sys.argv) < 3:
        print("Usage: python part2_mosaic.py <img1> <img2> [img3]")
        sys.exit(1)

    img3_path = sys.argv[3] if len(sys.argv) >= 4 else None
    run_part2(sys.argv[1], sys.argv[2], img3_path, out_dir="output_part2")