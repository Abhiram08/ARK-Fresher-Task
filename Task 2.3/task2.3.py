"""
ARK Fresher Selection Task 2.3: Optical Flow from Scratch

Put the task video next to this file as video.mp4, then run:
    python task2.3.py

Outputs: flow.mp4, flow_frame.png, collision.png, left_runner.png,
right_runner.png, matching.png
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------- shared helpers (used by every part) ----------
def gray(f):
    """Grayscale copy of a frame, as floats."""
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)

def load_video(path):
    """Return colour frames, gray frames and fps."""
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, [gray(f) for f in frames], fps

def box(img, w=7):
    """Sum over a w x w window around each pixel."""
    return cv2.boxFilter(img, -1, (w, w), normalize=False)

def features(g):
    """Pick up to 100 corners (smaller eigenvalue score)."""
    Iy, Ix = np.gradient(g)
    a, b, c = box(Ix*Ix), box(Ix*Iy), box(Iy*Iy)
    m = (a + c)/2 - np.sqrt(((a - c)/2)**2 + b**2)
    limit, pts = 0.01 * m.max(), []
    for _ in range(100):
        y, x = np.unravel_index(np.argmax(m), m.shape)
        if m[y, x] <= limit:
            break
        pts.append((x, y))
        cv2.circle(m, (int(x), int(y)), 10, 0, -1)
    return np.array(pts, dtype=float).reshape(-1, 2)

def lk_pyr(g1, g2, pts, levels=3, w=15, iters=10):
    """Pyramidal Lucas-Kanade: movement of each point from g1 to g2."""
    P1, P2 = [g1], [g2]
    for _ in range(levels - 1):
        P1.append(cv2.pyrDown(P1[-1]))
        P2.append(cv2.pyrDown(P2[-1]))
    grads = [np.gradient(im) for im in P1]
    flows = []
    for x, y in pts:
        d = np.zeros(2)
        for L in reversed(range(levels)):
            d *= 2
            p = (float(x) / 2**L, float(y) / 2**L)
            Iy, Ix = grads[L]
            I = cv2.getRectSubPix(P1[L], (w, w), p)
            A = np.stack([cv2.getRectSubPix(Ix, (w, w), p).ravel(),
                          cv2.getRectSubPix(Iy, (w, w), p).ravel()], axis=1)
            for _ in range(iters):
                J = cv2.getRectSubPix(P2[L], (w, w), (p[0] + float(d[0]), p[1] + float(d[1])))
                step = np.linalg.lstsq(A.T @ A, -A.T @ (J - I).ravel(), rcond=None)[0]
                d += step
                if np.linalg.norm(step) < 0.01:
                    break
        flows.append(d)
    return np.array(flows)

def track_checked(g1, g2, p):
    """Track points and apply the forward-backward check."""
    fwd = lk_pyr(g1, g2, p, w=21)
    bwd = lk_pyr(g2, g1, p + fwd, w=21)
    good = np.linalg.norm(fwd + bwd, axis=1) < 1.0
    return fwd, good

def camera(a, b):                       # background movement from frame a to b
    p = features(G[a][:260])
    fwd, good = track_checked(G[a], G[b], p)
    M, _ = cv2.estimateAffinePartial2D(p[good], (p + fwd)[good])
    return M


# ---------- Part 1: optical flow video ----------
def flow_video(fps):
    """Write flow.mp4 with flow arrows."""
    h, w = G[0].shape
    vid = cv2.VideoWriter('flow.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    p = features(G[0])
    for n in range(1, len(G)):
        g_old, g, f = G[n-1], G[n], F[n].copy()
        if np.abs(g - g_old).mean() > 30:
            print('cut at frame', n)
            p = features(g)
        elif len(p):
            fwd, good = track_checked(g_old, g, p)
            for (x, y), (u, v) in zip(p[good], fwd[good]):
                if np.hypot(u, v) > 0.5:
                    cv2.arrowedLine(f, (int(x), int(y)), (int(x + 3*u), int(y + 3*v)), (0, 255, 255), 1)
            p = (p + fwd)[good]
            if len(p) < 40:
                p = features(g)
        vid.write(f)
        if n == 10:
            cv2.imwrite('flow_frame.png', f)
    vid.release()


# ---------- Part 2: runner trajectories ----------
def blobs(n, k=4):
    """Moving dark regions in frame n as (area, centre)."""
    h, w = G[n].shape
    diffs = []
    for m in (n - k, n + k):
        warped = cv2.warpAffine(F[m], camera(m, n), (w, h), borderMode=cv2.BORDER_REPLICATE)
        diffs.append(np.linalg.norm(cv2.absdiff(F[n], warped).astype(np.float32), axis=2))
    mask = ((np.minimum(*diffs) > 40) & (G[n] < 140)).astype(np.uint8)
    mask[:240] = 0        # above the runners
    mask[330:] = 0        # below the runners
    mask[:, :85] = 0      # left border
    mask[:, 765:] = 0     # right border
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    num, _, stats, cen = cv2.connectedComponentsWithStats(mask)
    return [(stats[i, 4], cen[i]) for i in range(1, num) if stats[i, 4] > 60]

def track_runners():
    """Link blobs into one path per runner."""
    found = {n: blobs(n) for n in range(160, 217, 2)}

    def track(start):
        pos = {}
        for order in (range(188, 217, 2), range(188, 159, -2)):
            p, v = np.array(start, float), np.zeros(2)
            for n in order:
                near = [t for t in found[n] if np.linalg.norm(t[1] - (p + v)) < 35]
                if near:
                    c = max(near, key=lambda t: t[0])[1]
                    if n != 188:
                        v = 0.5*v + 0.5*(c - p)
                    p = pos[n] = c
                else:
                    p = p + v
        return dict(sorted(pos.items()))

    return track((175, 288)), track((675, 289))


# ---------- Part 3: collision prediction ----------
def predict_collision(left, right):
    """Fit straight paths in frame 216 view and find where they meet."""
    H = {216: np.eye(3)}
    for n in range(214, 159, -2):
        H[n] = H[n+2] @ np.vstack([camera(n, n+2), [0, 0, 1]])

    def stable(path):
        t = np.array(list(path))
        P = np.array([(H[n] @ [x, y, 1])[:2] for n, (x, y) in path.items()])
        return t, P

    def fit(t, P):
        use = t >= 188
        return np.polyfit(t[use], P[use, 0], 1), np.polyfit(t[use], P[use, 1], 1)

    tl, L = stable(left)
    tr, R = stable(right)
    (xl, yl), (xr, yr) = fit(tl, L), fit(tr, R)
    tc = (xr[1] - xl[1]) / (xl[0] - xr[0])
    cx = np.polyval(xl, tc)
    cy = (np.polyval(yl, tc) + np.polyval(yr, tc)) / 2
    print('collision at frame', round(tc), 'point', round(cx), round(cy))

    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(F[216], cv2.COLOR_BGR2RGB))
    for t, P, fx, fy, col in ((tl, L, xl, yl, 'red'), (tr, R, xr, yr, 'yellow')):
        plt.plot(P[:, 0], P[:, 1], '.', color=col)
        future = np.linspace(t[-1], tc, 20)
        plt.plot(np.polyval(fx, future), np.polyval(fy, future), '--', color=col)
    plt.plot(cx, cy, 'x', color='magenta', ms=14, mew=3)
    plt.xlim(-80, 930)
    plt.ylim(392, 0)
    plt.axis('off')
    plt.savefig('collision.png', dpi=150, bbox_inches='tight')
    plt.close()
    return L, R, cx, cy


# ---------- Part 4: one trajectory plot per runner ----------
def plot_trajectories(L, R, cx, cy):
    """Save one path plot per runner."""
    for P, name in ((L, 'left'), (R, 'right')):
        plt.figure(figsize=(9, 3))
        plt.plot(P[:, 0], P[:, 1], '.-', label='path')
        plt.plot(cx, cy, 'mx', ms=12, mew=3, label='predicted collision')
        plt.gca().invert_yaxis()
        plt.title(name + ' runner')
        plt.xlabel('x (px)')
        plt.ylabel('y (px)')
        plt.legend()
        plt.savefig(name + '_runner.png', dpi=150, bbox_inches='tight')
        plt.close()


# ---------- Part 5: feature matching ----------
def match_features():
    """ORB matching between frames 188 and 212."""
    img1, img2 = F[188], F[212]
    orb = cv2.ORB_create(1000)
    k1, d1 = orb.detectAndCompute(img1, None)
    k2, d2 = orb.detectAndCompute(img2, None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst)
    keep = [m for m, i in zip(good, inl.ravel()) if i]
    print(len(pairs), 'tried,', len(good), 'after ratio test,', len(keep), 'after RANSAC')
    print('zoom =', np.hypot(M[0, 0], M[1, 0]))
    cv2.imwrite('matching.png', cv2.drawMatches(img1, k1, img2, k2, keep[:50], None, flags=2))


# ---------- run: comment out any part you don't want ----------
if __name__ == '__main__':
    F, G, fps = load_video('video.mp4')

    flow_video(fps)                                  # Part 1
    left, right = track_runners()                    # Part 2
    L, R, cx, cy = predict_collision(left, right)    # Part 3 (needs 2)
    plot_trajectories(L, R, cx, cy)                  # Part 4 (needs 2 and 3)
    match_features()                                 # Part 5
