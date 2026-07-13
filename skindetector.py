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
    def __init__(self):
        if not _HAS_MTCNN:
            raise ImportError(
                "MTCNN is not installed. Please install it using 'pip install mtcnn tensorflow' to use face detection features."
            )
        self._detector = MTCNN()
    
    def detect_faces(self, image: np.ndarray) -> List[FaceDetection]:
        #face detection using MTCNN
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raw = self._detector.detect_faces(image_rgb)
        faces = []
        for face in raw:
            x,y,w,h = face['box']
            x,y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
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
    def __init__(self, p: float = 6.0):
        self.p = p

    def correct(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float64)
        #Minkowski norm for each channel
        channel_norms = np.power(np.mean(np.power(image, self.p), axis=(0, 1)), 1/self.p)
        channel_norms = np.clip(channel_norms, 1e-6, None)  # Avoid division by zero

        avg_norm = np.mean(channel_norms)
        gains = avg_norm / channel_norms

        corrected_image = image * gains.reshape(1,1,3)
        corrected = np.clip(corrected_image, 0, 255).astype(np.uint8)
        
        return corrected
    
#SKIN REGION MASKING

class SkinRegionExtractor:
    #extracts skin regions and cuts out eyes, mouth, hair, background, and clothing which may fall inside the box
    def __init__(self, eye_radius_frac: float = 0.13, mouth_radius_frac: float = 0.15):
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
    def __init__(self):
        self.face_detector = FaceDetector()
        self.normalizer = IlluminantNormalizer(p = 6)
        self.mask_builder = SkinRegionExtractor()
        self.classifier = SkinToneClassifier()

    def run(self, image:np.ndarray) -> Optional[SkinToneResult]:
        faces = self.face_detector.detect_faces(image)
        face = self.face_detector.largest_face(faces)
        if face is None:
            return None
        
        corrected = self.normalizer.correct(image)
        mask = self.mask_builder.build_mask(corrected, face)
        result = self.classifier.classify(corrected, mask)
        if result is not None:
            result.face = face
        return result
    
def mst_hex(index: int) -> str:
    return MST_HEX[index]