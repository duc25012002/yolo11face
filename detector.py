import time
import numpy as np
import cv2
from ultralytics import YOLO

class StoreTracker:
    def __init__(self, model_path="yolo11n.pt", line_p1=(100, 300), line_p2=(500, 300), tracker_type="bytetrack.yaml"):
        """
        Initialize the StoreTracker with YOLO11 model and counting line coordinates.
        """
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.tracker_type = tracker_type
        
        # Counting line
        self.line_p1 = line_p1
        self.line_p2 = line_p2
        
        # Metrics
        self.in_count = 0
        self.out_count = 0
        self.inside_count = 0
        
        # Track history: {track_id: [list of (x, y) centroids]}
        self.track_history = {}
        
        # Tracked times: {track_id: {'first_seen': float, 'last_seen': float}}
        self.track_times = {}
        
        # Crossed IDs to avoid duplicate counting: {track_id}
        self.crossed_ids = set()
        
        # Completed tracks log (for exporting/viewing dwell times)
        # List of dicts: {'id': int, 'enter_time': str, 'exit_time': str, 'dwell_time': float, 'status': str}
        self.dwell_log = []
        
        # Heatmap matrix
        self.heatmap = None
        self.heatmap_decay = 0.99  # slow decay to prioritize recent activity or persist indefinitely
        
        # Cooldown to show glow effect on line: float timestamp
        self.line_crossed_time = 0
        self.line_crossed_glow_duration = 0.5 # seconds
        
    def set_line(self, p1, p2):
        self.line_p1 = p1
        self.line_p2 = p2

    def reset_counts(self):
        self.in_count = 0
        self.out_count = 0
        self.crossed_ids.clear()
        self.dwell_log.clear()
        self.track_times.clear()
        self.track_history.clear()
        if self.heatmap is not None:
            self.heatmap.fill(0)

    def _ccw(self, A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

    def _intersect(self, A, B, C, D):
        """
        Check if line segment AB intersects with line segment CD.
        """
        return self._ccw(A, C, D) != self._ccw(B, C, D) and self._ccw(A, B, C) != self._ccw(A, B, D)

    def _determine_direction(self, A, B, P1, P2):
        """
        Determine direction of crossing using cross product.
        A: previous point, B: current point
        P1, P2: counting line points
        """
        # Vector representing the counting line
        line_vector = np.array([P2[0] - P1[0], P2[1] - P1[1]])
        # Vector representing the movement of the object
        move_vector = np.array([B[0] - A[0], B[1] - A[1]])
        
        # Cross product in 2D
        cross_prod = line_vector[0] * move_vector[1] - line_vector[1] * move_vector[0]
        
        # Positive cross product = In, Negative = Out
        if cross_prod > 0:
            return "in"
        else:
            return "out"

    def process_frame(self, frame, conf=0.25, iou=0.45, reverse_direction=False):
        """
        Process a single video frame. Detect, track, count, and build heatmap.
        """
        h, w = frame.shape[:2]
        
        # Initialize heatmap if not done
        if self.heatmap is None or self.heatmap.shape[:2] != (h, w):
            self.heatmap = np.zeros((h, w), dtype=np.float32)
        else:
            # Apply slight decay so heatmap changes over time dynamically
            self.heatmap *= 0.995
            
        # Run YOLO11 Tracking on frame
        # classes=[0] tracks only persons
        results = self.model.track(
            source=frame,
            persist=True,
            classes=[0],
            conf=conf,
            iou=iou,
            tracker=self.tracker_type,
            verbose=False
        )
        
        annotated_frame = frame.copy()
        current_time = time.time()
        
        # Clear inside count and recount based on currently active tracks
        current_active_ids = set()
        
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, confidence in zip(boxes, track_ids, confs):
                track_id = int(track_id)
                current_active_ids.add(track_id)
                
                # Use bottom-center (feet) instead of centroid for much more stable line-crossing
                x1, y1, x2, y2 = box
                cx, cy = int((x1 + x2) / 2), int(y2)
                
                # Accumulate heatmap at person center
                # Use a larger Gaussian blob for visual aesthetics
                cv2.circle(self.heatmap, (cx, cy), 35, 1.0, -1)
                
                # Update tracking history
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                    # Initialize track time
                    self.track_times[track_id] = {
                        'first_seen': current_time,
                        'last_seen': current_time
                    }
                else:
                    self.track_times[track_id]['last_seen'] = current_time
                    
                self.track_history[track_id].append((cx, cy))
                
                # Keep history short (e.g., last 30 frames)
                if len(self.track_history[track_id]) > 30:
                    self.track_history[track_id].pop(0)
                    
                # Check for line crossing if we have at least 2 points
                if len(self.track_history[track_id]) >= 2:
                    p_prev = self.track_history[track_id][-2]
                    p_curr = self.track_history[track_id][-1]
                    
                    # If this ID hasn't crossed yet, check intersection
                    if track_id not in self.crossed_ids:
                        if self._intersect(p_prev, p_curr, self.line_p1, self.line_p2):
                            direction = self._determine_direction(p_prev, p_curr, self.line_p1, self.line_p2)
                            if reverse_direction:
                                direction = "out" if direction == "in" else "in"
                            if direction == "in":
                                self.in_count += 1
                            else:
                                self.out_count += 1
                                
                            self.crossed_ids.add(track_id)
                            self.line_crossed_time = current_time
                            
                # Draw visual components on the frame
                # Import here to avoid circular dependencies
                from utils import draw_glowing_box
                annotated_frame = draw_glowing_box(
                    annotated_frame, 
                    box, 
                    label=f"Person ({confidence:.2f})", 
                    color=(0, 255, 242), 
                    track_id=track_id
                )
                
                # Draw the trajectory path
                history = self.track_history[track_id]
                for i in range(1, len(history)):
                    cv2.line(annotated_frame, history[i-1], history[i], (0, 255, 242), 1, lineType=cv2.LINE_AA)
                    
        # Update inside count
        self.inside_count = len(current_active_ids)
        
        # Check for expired/lost tracks to calculate dwell times
        lost_ids = []
        for tid, tinfo in list(self.track_times.items()):
            # If not seen for more than 5 seconds, assume they left
            if current_time - tinfo['last_seen'] > 5.0:
                dwell_sec = tinfo['last_seen'] - tinfo['first_seen']
                
                # Only log if they stayed for at least 0.5s to filter out noise
                if dwell_sec >= 0.5:
                    enter_str = time.strftime('%H:%M:%S', time.localtime(tinfo['first_seen']))
                    exit_str = time.strftime('%H:%M:%S', time.localtime(tinfo['last_seen']))
                    
                    status = "Đã đi qua vạch" if tid in self.crossed_ids else "Chưa đi qua vạch"
                    
                    self.dwell_log.append({
                        'id': tid,
                        'enter_time': enter_str,
                        'exit_time': exit_str,
                        'dwell_time': round(dwell_sec, 2),
                        'status': status
                    })
                    
                lost_ids.append(tid)
                
        for tid in lost_ids:
            del self.track_times[tid]
            if tid in self.track_history:
                del self.track_history[tid]
                
        # Draw counting line
        from utils import draw_fancy_line
        is_recently_crossed = (current_time - self.line_crossed_time) < self.line_crossed_glow_duration
        annotated_frame = draw_fancy_line(
            annotated_frame,
            self.line_p1,
            self.line_p2,
            f"Vach Dem (IN: {self.in_count} | OUT: {self.out_count})",
            color=(0, 0, 255),
            thickness=2,
            is_crossed=is_recently_crossed
        )
        
        return annotated_frame

    def generate_heatmap_overlay(self, original_frame):
        """
        Generate and return heatmap overlay blended with original frame.
        """
        if self.heatmap is None:
            return original_frame
            
        # Normalize heatmap to 0-255
        heatmap_norm = np.zeros_like(self.heatmap, dtype=np.uint8)
        cv2.normalize(self.heatmap, heatmap_norm, 0, 255, cv2.NORM_MINMAX)
        
        # Apply Gaussian blur to smooth the heatmap blobs
        heatmap_blur = cv2.GaussianBlur(heatmap_norm, (15, 15), 0)
        
        # Apply Colormap JET (Blue to Red)
        heatmap_color = cv2.applyColorMap(heatmap_blur, cv2.COLORMAP_JET)
        
        # Blend heatmap with original frame
        # Where heatmap is 0, keep original frame.
        alpha = 0.5
        overlay = cv2.addWeighted(original_frame, 1 - alpha, heatmap_color, alpha, 0)
        
        # Create a mask to only overlay heatmap where there is activity
        mask = heatmap_blur > 10
        blended = original_frame.copy()
        blended[mask] = overlay[mask]
        
        return blended
