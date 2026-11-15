import glob
import numpy as np
import cv2

# ---- Settings ----
IMAGES_GLOB = "calib_images/*.jpg"
PATTERN = (8, 5)                     # INNER corners (cols, rows): 9x6 squares -> 8x5 corners
SQUARE_SIZE = 0.031                  # meters (31 mm)
SHOW = True

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_SIZE

objpoints, imgpoints = [], []
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

images = sorted(glob.glob(IMAGES_GLOB))
if not images:
    raise SystemExit(f"No images found for {IMAGES_GLOB}. Run capture.py first.")
img_size = None

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]  # (width, height)
    if img_size is None:
        img_size = size
    elif size != img_size:   # all images must share one resolution
        raise SystemExit(f"Mixed resolutions: {fname} is {size}, expected {img_size}")

    found, corners = cv2.findChessboardCorners(
        gray, PATTERN,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        print(f"[skip] no corners: {fname}")
        continue

    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    objpoints.append(objp)
    imgpoints.append(corners)

    if SHOW:
        cv2.drawChessboardCorners(img, PATTERN, corners, found)
        cv2.imshow("corners", img)
        cv2.waitKey(150)

cv2.destroyAllWindows()
print(f"Using {len(objpoints)}/{len(images)} images at {img_size}")

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_size, None, None)

print(f"RMS reprojection error: {rms:.4f} px")
print("Camera matrix K:\n", K)
print("Distortion [k1 k2 p1 p2 k3]:\n", dist.ravel())

errors = []
for i in range(len(objpoints)):
    proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
    errors.append(cv2.norm(imgpoints[i], proj, cv2.NORM_L2) / len(proj))
print(f"Mean per-image error: {np.mean(errors):.4f} px (max {np.max(errors):.4f})")

np.savez("calibration.npz", K=K, dist=dist, img_size=img_size, rms=rms)

test = cv2.imread(images[0])
newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, img_size, alpha=0, newImgSize=img_size)
undist = cv2.undistort(test, K, dist, None, newK)
x, y, w, h = roi
cv2.imwrite("undistorted.jpg", undist[y:y+h, x:x+w])
