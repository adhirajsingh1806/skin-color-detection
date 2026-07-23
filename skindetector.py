import numpy as np
import cv2

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict

from monkscale import ClassifyMST, MST_HEX

try:
    from mtcnn import MTCNN
    _HAS_MTCNN = True
except ImportError:
    _HAS_MTCNN = False

#DATA CONTAINERS

@dataclass
class FaceDetection:
    box: Tuple[int, int, int, int]  # (x, y, width, height)
    keypoints: Dict[str, Tuple[int, int]]  # {'left_eye': (x, y), 'right_eye': (x, y), 'nose': (x, y), 'mouth_left': (x, y), 'mouth_right': (x, y)}
    confidence: float  # Confidence score of the detection

@dataclass
class SkinToneResult:
    mst_index: int
    lab_color: np.ndarray
    delta_e: float
    confidence: float
    cluster_fraction: float
    all_distances: Dict[int, float] = field(default_factory=dict)  # Mapping of MST index to distance
    face: Optional[FaceDetection] = None  # Optional face detection data

#FACE DETECTION

class FaceDetector:
    #to ensure face detection is only initialized if MTCNN is available
    def __init__(self, max_dimension: int = 1280):
        if not _HAS_MTCNN:
            raise ImportError(
                "MTCNN is not installed. Please install it using 'pip install mtcnn tensorflow' to use face detection features."
            )
        self._detector = MTCNN()
        self.max_dimension = max_dimension

    def detect_faces(self, image: np.ndarray) -> List[FaceDetection]:
        #face detection using MTCNN
        h0,w0 = image.shape[:2]
        longest = max(h0,w0)
        scale = 1.0
        detect_img = image
        if longest > self.max_dimension:
            scale = self.max_dimension/float(longest)
            detect_img = cv2.resize(
                image, (int(round(w0*scale)), int(round(h0*scale))),
                interpolation = cv2.INTER_AREA,
            )

        image_rgb = cv2.cvtColor(detect_img, cv2.COLOR_BGR2RGB)
        raw = self._detector.detect_faces(image_rgb)

        inv_scale = 1.0/scale
        faces = []
        for face in raw:
            x,y,w,h = face['box']
            x,y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
            if scale != 1.0:
                x,y,w,h = (int(round(v*inv_scale)) for v in (x,y,w,h))
                keypoints = {
                    k: (int(round(px*inv_scale)), int(round(py*inv_scale)))
                    for k, (px,py) in face["keypoints"].items()
                }
            else:
                keypoints = face["keypoints"]
            faces.append(FaceDetection(
                box=(x, y, w, h),
                keypoints=face['keypoints'],
                confidence=face.get('confidence', 1.0)
            ))
        return faces
    
    @staticmethod
    def largest_face(faces: List[FaceDetection]) -> Optional[FaceDetection]:
        #return the largest face based on area
        if not faces:
            return None
        return max(faces, key = lambda f: f.box[2] * f.box[3])  # width * height
    
#ILLUMINANT CORRECTION

class IlluminantNormalizer:
    #color-constancy correction using Shades of Gray algorithm
    def __init__(self, p: float = 6.0, preserve_luminance: bool = True):
        self.p = p
        self.preserve_luminance = preserve_luminance

    def correct(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float64)
        #Minkowski norm for each channel
        channel_norms = np.power(np.mean(np.power(image, self.p), axis=(0, 1)), 1/self.p)
        channel_norms = np.clip(channel_norms, 1e-6, None)  # Avoid division by zero

        avg_norm = np.mean(channel_norms)
        gains = avg_norm / channel_norms

        if self.preserve_luminance:
            geo_mean = np.exp(np.mean(np.log(gains)))
            gains = gains/geo_mean

        corrected_image = image * gains.reshape(1,1,3)
        corrected = np.clip(corrected_image, 0, 255).astype(np.uint8)
        
        return corrected
    
class ScleraWhiteBalancer:
    #uses sclera of the eye as a white reference for chromatic-adaptation gain
    def __init__(self, patch_frac: float = 0.35, top_percentile: float = 92.0):
        self.patch_frac = patch_frac
        self.top_percentile = top_percentile

    def sample_eye_patch(self, image: np.ndarray, center, radius: int):
        h,w = image.shape[:2]
        cx,cy = int(center[0]), int(center[1])
        r = max(3,radius)
        x0, x1 = max(0,cx-r), min(w,cx+r)
        y0, y1 = max(0,cy-r), min(h, cy+r)
        if x1 <= x0 or y1 <= y0:
            return None
        return image[y0:y1, x0:x1].reshape(-1,3).astype(np.float64)
    
    def estimate_gains(self, image: np.ndarray, face: "FaceDetection"):
        w,h = face.box[2], face.box[3]
        radius = int(self.patch_frac * 0.13 * np.sqrt(w**2 + h**2))

        pixels = []
        for key in ("left_eye", "right_eye"):
            if key in face.keypoints:
                patch = self.sample_eye_patch(image, face.keypoints[key], radius)
                if patch is not None:
                    pixels.append(patch)
        if not pixels:
            return None
        
        all_pixels = np.concatenate(pixels, axis = 0)
        brightness = all_pixels.mean(axis = 1)
        thresh = np.percentile(brightness, self.top_percentile)
        candidates = all_pixels[brightness >= thresh]

        max_candidates = candidates.max(axis = 1)
        min_candidates = candidates.min(axis = 1)
        sat = (max_candidates - min_candidates)/np.clip(max_candidates, 1, None)

        if len(candidates) < 5:
            return None
        
        sclera_bgr = np.median(candidates, axis = 0)
        sclera_bgr = np.clip(sclera_bgr, 1e-6, None)
        target = np.mean(sclera_bgr) #neutral gray target = mean of 3 channels
        gains = target/sclera_bgr
        
        return gains
    
    def correct(self, image:np.ndarray, face: "FaceDetection") -> np.ndarray:
        gains = self.estimate_gains(image, face)
        if gains is None:
            return image #sclera signal is not enough, remains uncorrected
        
        img = image.astype(np.float64)*gains.reshape(1,1,3)
        
        return np.clip(img, 0, 255).astype(np.uint8)
        
    
#SKIN REGION MASKING

class SkinRegionExtractor:
    #extracts skin regions and cuts out eyes, mouth, hair, background, and clothing which may fall inside the box
    def __init__(self, eye_radius_frac: float = 0.13, mouth_radius_frac: float = 0.16):
        self.eye_radius_frac = eye_radius_frac
        self.mouth_radius_frac = mouth_radius_frac
    
    def build_mask(self, image: np.ndarray, face: FaceDetection) -> np.ndarray:
        #create a mask for skin regions based on face keypoints
        h_img, w_img = image.shape[:2]
        x,y,w,h = face.box
        x2,y2 = min(w_img, x+w), min(h_img, y+h)
        x,y = max(0, x), max(0, y)

        mask = np.zeros((h_img, w_img), dtype=np.uint8)
        pad_x, pad_y = int(0.08 * w), int(0.05 * h)
        cv2.rectangle(mask, (x+pad_x, y+pad_y),(max(x+pad_x, x2-pad_x), max(y+pad_y, y2-pad_y)), 255, -1)

        face_diag = np.sqrt(w**2 + h**2)
        eye_radius = int(self.eye_radius_frac * face_diag)
        mouth_radius = int(self.mouth_radius_frac * face_diag)

        for key in  ['left_eye', 'right_eye']:
            if key in face.keypoints:
                cv2.circle(mask, tuple(map(int, face.keypoints[key])), eye_radius, 0, -1)

        if 'mouth_left' in face.keypoints and 'mouth_right' in face.keypoints:
            mouth_center = ((face.keypoints['mouth_left'][0] + face.keypoints['mouth_right'][0]) // 2,
                            (face.keypoints['mouth_left'][1] + face.keypoints['mouth_right'][1]) // 2)
            cv2.circle(mask, mouth_center, mouth_radius, 0, -1)

        #morphological operations to refine the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask
    
#LAB color conversion and skin tone classification

class SkinToneClassifier:
    def __init__(self, k_clusters: int = 3, metric: str = 'CIE2000', random_state: int = 42):
        self.k_clusters = k_clusters
        self.metric = metric
        self.random_state = random_state
        
    @staticmethod
    def bgr_to_lab(image: np.ndarray) -> np.ndarray:
        #vectorized conversion from BGR to LAB color space
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_image[:,:,0] *= 100.0 / 255.0  # Scale L channel to [0, 100]
        lab_image[:,:,1] -= 128.0  
        lab_image[:,:,2] -= 128.0 # Scale a and b channels to [-128, 127]
        
        return lab_image
    
    def classify(self, image: np.ndarray, mask: np.ndarray) -> Optional[SkinToneResult]:
        from sklearn.cluster import KMeans

        ys, xs = np.where(mask > 0)
        if len(xs) < 50:
            return None  # Not enough skin pixels to classify

        lab_img = self.bgr_to_lab(image)
        samples = lab_img[ys, xs, :]

        n_clusters = min(self.k_clusters, max(1, len(samples)//30))
        km = KMeans(n_clusters = n_clusters, n_init = 8, random_state = self.random_state)
        labels = km.fit_predict(samples)
        centers = km.cluster_centers_

        #find the largest cluster whose hue angle falls into plausible skin range
        best_cluster, best_score = None, -1
        for cluster_index in range(n_clusters):
            member_mask = labels == cluster_index
            fraction = member_mask.mean()
            L, a, b = centers[cluster_index]
            hue_angle = np.degrees(np.arctan2(b, a)) % 360
            chroma = np.sqrt(a**2 + b**2)

            plausible = (0<=hue_angle<=90 or hue_angle>=340) and chroma>2 and 5<L<98
            if not plausible:
                continue
            if fraction > best_score:
                best_score = fraction
                best_cluster = cluster_index

        if best_cluster is None:
            #fall back to largest cluster if no plausible skin cluster is found
            counts = np.bincount(labels)
            best_cluster = int(np.argmax(counts))
            best_score = counts[best_cluster]/len(labels)

        member_samples = samples[labels == best_cluster]
        #use median rather than kmeans centroid mean for final color
        skin_lab = np.median(member_samples, axis = 0)

        mst_index, delta_e, all_dist = ClassifyMST(skin_lab, metric=self.metric)

        sorted_d = sorted(all_dist.values())
        margin = (sorted_d[1] - sorted_d[0]) if len(sorted_d) > 1 else 0.0
        margin_score = np.clip(margin/5.0, 0, 1)
        confidence =  float(0.6*best_score+0.4*margin_score)

        return SkinToneResult(
            mst_index = mst_index,
            lab_color = skin_lab,
            delta_e = delta_e,
            confidence = confidence,
            cluster_fraction = float(best_score),
            all_distances = all_dist
        )
    
#End to end pipeline

class SkinToneDetectionPipeline:
    def __init__(self, correction: str = "sclera_then_grayworld"):
        self.correction = correction
        self.face_detector = FaceDetector()
        self.normalizer = IlluminantNormalizer(p = 6, preserve_luminance=True)
        self.sclera_balancer = ScleraWhiteBalancer()
        self.mask_builder = SkinRegionExtractor()
        self.classifier = SkinToneClassifier(k_clusters = 3, metric="CIE2000")

    def apply_correction(self, image:np.ndarray, face: FaceDetection)->np.ndarray:
        if self.correction == "none":
            return image
        if self.correction == "grayworld":
            return self.normalizer.correct(image)
        if self.correction == "sclera":
            return self.sclera_balancer.correct(image, face)
        if self.correction == "sclera_then_grayworld":
            sclera_gains = self.sclera_balancer.estimate_gains(image, face)
            if sclera_gains is not None:
                img = image.astype(np.float64)*sclera_gains.reshape(1,1,3)
                return np.clip(img,0,255).astype(np.uint8)
            return self.normalizer.correct(image)
        raise ValueError(f"Unknown correction mode: {self.correction}")

    def run(self, image:np.ndarray) -> Optional[SkinToneResult]:
        faces = self.face_detector.detect_faces(image)
        face = self.face_detector.largest_face(faces)
        if face is None:
            return None
        
        corrected = self.apply_correction(image, face)
        mask = self.mask_builder.build_mask(corrected, face)
        result = self.classifier.classify(corrected, mask)
        if result is not None:
            result.face = face
        return result
    
def mst_hex(index: int) -> str:
    return MST_HEX[index]