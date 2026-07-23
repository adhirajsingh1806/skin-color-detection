import argparse
import cv2
import numpy as np

from skindetector import SkinToneDetectionPipeline, mst_hex
from calibratebias import BiasCalibrator

def annotate(image: np.ndarray, result) -> np.ndarray:
    out = image.copy()
    if result is None or result.face is None:
        cv2.putText(out, "No face/skin detected",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return out
    
    x,y,w,h = result.face.box
    cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,0), 2)

    swatch_bgr = tuple(int(c) for c in cv2.cvtColor(
        np.uint8([[[
            int(mst_hex(result.mst_index)[5:7], 16),
            int(mst_hex(result.mst_index)[3:5], 16),
            int(mst_hex(result.mst_index)[1:3], 16),
        ]]]), cv2.COLOR_RGB2BGR)[0,0])
    cv2.rectangle(out, (x, y-40), (x+40, y), swatch_bgr, -1)

    label = f"{result.mst_index} dE00 = {result.delta_e:.1f} conf = {result.confidence:.2f}"
    cv2.putText(out, label, (x + 50, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, label, (x + 50, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type = str, help = "Path to an input image")
    parser.add_argument("--webcam", action = "store_true", help = "Use the default webcam")
    parser.add_argument("--camera-index", type = int, default = 0)
    parser.add_argument("--save", type = str, default = None, help = "where to save annotated output in image mode")
    
    args = parser.parse_args()

    pipeline = SkinToneDetectionPipeline()
    cal = BiasCalibrator.load("mst_calibration.json")   # load ONCE, before the loop/branches

    if args.image:
        img = cv2.imread(args.image)
        result = pipeline.run(img)                        # inference happens here
        if result is not None:
            corrected_index = cal.apply(result.mst_index)  # apply calibration right after
            print(f"Raw MST: {result.mst_index}  ->  Calibrated MST: {corrected_index}")
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(args.image)
        result = pipeline.run(img)
        if result is None:
            print("No face detected or not enough visible skin.")
        else:
            print(f"MST index: {result.mst_index} ({mst_hex(result.mst_index)})")
            print(f"Skin Lab (L*,a*,b*): {result.lab_color}")
            print(f"Delta E to anchor: {result.delta_e:.2f}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Cluster fraction: {result.cluster_fraction:.2f}")
        
        out = annotate(img, result)
        save_path = args.save or "annotated_output.jpg"
        cv2.imwrite(save_path,out)
        print(f"Annotated image saved to {save_path}")

    elif args.webcam:
        capture = cv2.VideoCapture(args.camera_index)
        if not capture.isOpened():
            raise RuntimeError("Could not open webcam.")
        print("Press 'q' to quit.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = pipeline.run(frame)
            if result is not None:
                corrected_index = cal.apply(result.mst_index)
            out = annotate(frame, result)
            cv2.imshow("Skin Tone Detector", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        capture.release()
        cv2.destroyAllWindows()

    else:
        parser.print_help()

if __name__ == "__main__":
    main()