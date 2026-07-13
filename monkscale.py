import numpy as np
import cv2

#Monk Scale hex values
MST_HEX = {
    "MST_01": "#f6ede4",
    "MST_02": "#f3e7db",
    "MST_03": "#f7ead0",
    "MST_04": "#eadaba",
    "MST_05": "#d7bd96",
    "MST_06": "#a07e56",
    "MST_07": "#825c43",
    "MST_08": "#604134",
    "MST_09": "#3a312a",
    "MST_10": "#292420"
}

def HexToBGR(hex_color: str) -> np.ndarray:
    #convert hex to openCV BGR format
    hex_color = hex_color.lstrip('#')
    b = int(hex_color[4:6], 16)
    g = int(hex_color[2:4], 16)
    r = int(hex_color[0:2], 16)
    return np.array([b, g, r], dtype=np.uint8)

def BGRpixToLAB(bgr_pixel: np.ndarray) -> np.ndarray:
    #convert BGR pixel to LAB color space
    bgr_pixel = np.uint8(bgr_pixel.reshape(1, 1, 3))  # Reshape to (1, 1, 3)
    lab_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2LAB)[0,0].astype(np.float64)
    L = lab_pixel[0] * (100 / 255.0)
    A = lab_pixel[1] - 128
    B = lab_pixel[2] - 128
    return np.array([L, A, B], dtype=np.float64)

def BuildMSTLAB() -> dict:
    #build a dictionary of LAB values for each Monk Scale color
    mst_lab = {}
    for key, hex_color in MST_HEX.items():
        bgr_color = HexToBGR(hex_color)
        mst_lab[key] = BGRpixToLAB(bgr_color)
    return mst_lab

MSTLAB_table = BuildMSTLAB()

def EuclideanDistanceCIE76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    #calculate Euclidean distance between two LAB colors(CIE76)
    return float(np.linalg.norm(lab1 - lab2))

def EuclideanDistanceCIE2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    #calculate Euclidean distance between two LAB colors(CIE2000)
    L1, A1, B1 = lab1
    L2, A2, B2 = lab2
    
    kL = kC = kH = 1.0

    C1 = np.sqrt(A1 ** 2 + B1 ** 2)
    C2 = np.sqrt(A2 ** 2 + B2 ** 2)
    C_bar = (C1 + C2) / 2.0

    G = 0.5 * (1 - np.sqrt((C_bar ** 7) / (C_bar ** 7 + 25 ** 7 + 1e-12)))
    A1p = (1 + G) * A1
    A2p = (1 + G) * A2

    C1p = np.sqrt(A1p ** 2 + B1 ** 2)
    C2p = np.sqrt(A2p ** 2 + B2 ** 2)

    h1p = np.degrees(np.arctan2(B1, A1p)) % 360
    h2p = np.degrees(np.arctan2(B2, A2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if abs(dh) <= 180:
            dhp = dh
        elif dh > 180:
            dhp = dh - 360
        else:
            dhp = dh + 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    L_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0

    if C1p * C2p == 0: 
        h_bar = h1p + h2p
    else:
        hsum = h1p + h2p
        if abs(h1p - h2p) <= 180:
            h_bar = hsum / 2.0
        elif hsum < 360:
            h_bar = (hsum + 360) / 2.0
        else:
            h_bar = (hsum - 360) / 2.0

    T = (1 - 0.17 * np.cos(np.radians(h_bar - 30))
         + 0.24 * np.cos(np.radians(2 * h_bar))
         + 0.32 * np.cos(np.radians(3 * h_bar + 6))
         - 0.20 * np.cos(np.radians(4 * h_bar - 63)))

    d_theta = 30 * np.exp(-(((h_bar - 275) / 25) ** 2))
    Rc = 2 * np.sqrt((Cp_bar ** 7) / (Cp_bar ** 7 + 25 ** 7 + 1e-12))
    Sl = 1 + (0.015 * (L_bar - 50) ** 2) / np.sqrt(20 + (L_bar - 50) ** 2)
    Sc = 1 + 0.045 * Cp_bar
    Sh = 1 + 0.015 * Cp_bar * T
    Rt = -np.sin(np.radians(2 * d_theta)) * Rc

    dE = np.sqrt(
        (dLp / (kL * Sl)) ** 2
        + (dCp / (kC * Sc)) ** 2
        + (dHp / (kH * Sh)) ** 2
        + Rt * (dCp / (kC * Sc)) * (dHp / (kH * Sh))
    )
    return float(dE)    

def ClassifyMST(lab_pixel: np.ndarray, metric: str = 'CIE76'):
    #classify a LAB pixel to the closest Monk Scale color using specified metric
    if metric == 'CIE76':
        distance_func = EuclideanDistanceCIE76
    elif metric == 'CIE2000':
        distance_func = EuclideanDistanceCIE2000
    else:
        raise ValueError("Invalid metric. Choose 'CIE76' or 'CIE2000'.")

    distances = {
        key: distance_func(lab_pixel, lab_values) for key, lab_values in MSTLAB_table.items()
    }

    best_match = min(distances, key=distances.get)
    return best_match, distances[best_match], distances