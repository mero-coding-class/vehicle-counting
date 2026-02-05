"""
Simple Vehicle Counting System for Parking Lots
Uses YOLOv8 for vehicle detection
"""

import cv2
from ultralytics import YOLO
import numpy as np
import torch

class VehicleCounter:
    def __init__(self):
        # Load YOLOv8 model (nano version for speed)
        print("Loading YOLO model...")
        
        # Fix for PyTorch 2.6+ security - patch torch.load to use weights_only=False
        # YOLO models from Ultralytics are trusted sources
        original_load = torch.load
        def patched_load(*args, **kwargs):
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return original_load(*args, **kwargs)
        torch.load = patched_load
        
        self.model = YOLO('yolov8n.pt')
        
        # Restore original torch.load
        torch.load = original_load
        
        # Vehicle classes in COCO dataset
        self.vehicle_classes = ['car', 'motorcycle', 'bus', 'truck']
        
    def count_vehicles_in_image(self, image_path):
        """Count vehicles in a single image"""
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image {image_path}")
            return None
        
        # Detect objects
        results = self.model(img, verbose=False)
        
        # Count vehicles
        vehicle_count = 0
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get class name
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                confidence = float(box.conf[0])
                
                # Check if it's a vehicle
                if class_name in self.vehicle_classes and confidence > 0.5:
                    vehicle_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append({
                        'type': class_name,
                        'confidence': confidence,
                        'bbox': (x1, y1, x2, y2)
                    })
                    
                    # Draw bounding box
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name}: {confidence:.2f}"
                    cv2.putText(img, label, (x1, y1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add count text
        text = f"Total Vehicles: {vehicle_count}"
        cv2.putText(img, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return img, vehicle_count, detections
    
    def count_vehicles_in_video(self, video_path, output_path=None):
        """Count vehicles in a video"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        print("Processing video... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 3rd frame for speed
            if frame_count % 3 == 0:
                results = self.model(frame, verbose=False)
                
                vehicle_count = 0
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]
                        confidence = float(box.conf[0])
                        
                        if class_name in self.vehicle_classes and confidence > 0.5:
                            vehicle_count += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"{class_name}: {confidence:.2f}"
                            cv2.putText(frame, label, (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                text = f"Vehicles: {vehicle_count}"
                cv2.putText(frame, text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow('Vehicle Counter', frame)
            
            # Write frame
            if writer:
                writer.write(frame)
            
            # Check for 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"Processed {frame_count} frames")
    
    def count_vehicles_webcam(self):
        """Count vehicles from webcam feed"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Starting webcam... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect vehicles
            results = self.model(frame, verbose=False)
            
            vehicle_count = 0
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf[0])
                    
                    if class_name in self.vehicle_classes and confidence > 0.5:
                        vehicle_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"{class_name}: {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            text = f"Vehicles: {vehicle_count}"
            cv2.putText(frame, text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Vehicle Counter - Webcam', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    import sys
    
    counter = VehicleCounter()
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Image: python vehicle_counter.py image <image_path>")
        print("  Video: python vehicle_counter.py video <video_path> [output_path]")
        print("  Webcam: python vehicle_counter.py webcam")
        return
    
    mode = sys.argv[1].lower()
    
    if mode == 'image':
        if len(sys.argv) < 3:
            print("Please provide image path")
            return
        
        image_path = sys.argv[2]
        result_img, count, detections = counter.count_vehicles_in_image(image_path)
        
        if result_img is not None:
            print(f"\nDetected {count} vehicles:")
            for i, det in enumerate(detections, 1):
                print(f"  {i}. {det['type']} (confidence: {det['confidence']:.2f})")
            
            # Save result
            output_path = image_path.rsplit('.', 1)[0] + '_detected.jpg'
            cv2.imwrite(output_path, result_img)
            print(f"\nResult saved to: {output_path}")
            
            # Display
            cv2.imshow('Vehicle Detection', result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    elif mode == 'video':
        if len(sys.argv) < 3:
            print("Please provide video path")
            return
        
        video_path = sys.argv[2]
        output_path = sys.argv[3] if len(sys.argv) > 3 else None
        counter.count_vehicles_in_video(video_path, output_path)
    
    elif mode == 'webcam':
        counter.count_vehicles_webcam()
    
    else:
        print(f"Unknown mode: {mode}")
        print("Use 'image', 'video', or 'webcam'")


if __name__ == "__main__":
    main()
