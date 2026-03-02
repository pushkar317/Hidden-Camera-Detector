import cv2
import numpy as np
from datetime import datetime

class HiddenCameraDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.threshold_value = 240  # Higher default threshold
        self.min_area = 20
        self.max_area = 250
        self.min_circularity = 0.5
        
    def detect_ir_lights(self, frame):
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # Apply threshold
        _, thresh = cv2.threshold(blurred, self.threshold_value, 255, cv2.THRESH_BINARY)
        
        # Remove noise with morphological operations
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return contours, thresh
    
    def is_suspicious_spot(self, contour):
        """Check if a bright spot matches IR LED characteristics"""
        area = cv2.contourArea(contour)
        
        # Check size
        if not (self.min_area < area < self.max_area):
            return False, "Size"
        
        # Check circularity
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return False, "Perimeter"
        
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < self.min_circularity:
            return False, "Shape"
        
        # Check aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        if not (0.6 < aspect_ratio < 1.4):
            return False, "Ratio"
        
        return True, "OK"
    
    def mark_suspicious_areas(self, frame, contours):
        suspicious_count = 0
        false_positives = 0
        
        for contour in contours:
            is_suspicious, reason = self.is_suspicious_spot(contour)
            
            if is_suspicious:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "IR LED?", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                suspicious_count += 1
            else:
                false_positives += 1
        
        return frame, suspicious_count, false_positives
    
    def run_detection(self):
        print("=" * 50)
        print("Hidden Camera Detector Started")
        print("=" * 50)
        print("Controls:")
        print("  'q' - Quit")
        print("  's' - Save screenshot")
        print("  '+' - Increase threshold (less sensitive)")
        print("  '-' - Decrease threshold (more sensitive)")
        print("  'a' - Decrease min area")
        print("  'A' - Increase min area")
        print("=" * 50)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Could not read from camera")
                break
            
            # Detect IR lights
            contours, thresh = self.detect_ir_lights(frame)
            
            # Mark suspicious areas
            marked_frame, count, false_pos = self.mark_suspicious_areas(frame, contours)
            
            # Display information
            cv2.putText(marked_frame, f"Suspicious: {count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(marked_frame, f"Filtered: {false_pos}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(marked_frame, f"Threshold: {self.threshold_value}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(marked_frame, f"Min Area: {self.min_area}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frames
            cv2.imshow('Hidden Camera Detector', marked_frame)
            cv2.imshow('Threshold View', thresh)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, marked_frame)
                print(f"Screenshot saved: {filename}")
            elif key == ord('+') or key == ord('='):
                self.threshold_value = min(255, self.threshold_value + 5)
                print(f"Threshold: {self.threshold_value}")
            elif key == ord('-') or key == ord('_'):
                self.threshold_value = max(0, self.threshold_value - 5)
                print(f"Threshold: {self.threshold_value}")
            elif key == ord('a'):
                self.min_area = max(5, self.min_area - 5)
                print(f"Min Area: {self.min_area}")
            elif key == ord('A'):
                self.min_area = min(100, self.min_area + 5)
                print(f"Min Area: {self.min_area}")
        
        self.cleanup()
    
    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        print("Detector closed")

if __name__ == "__main__":
    detector = HiddenCameraDetector()
    detector.run_detection()