import cv2
import numpy as np

def draw_glowing_box(img, bbox, label, color=(0, 255, 242), track_id=None):
    """
    Draw a futuristic bounding box with glowing corners and clean typography.
    """
    x1, y1, x2, y2 = map(int, bbox)
    w, h = x2 - x1, y2 - y1
    
    # Draw thin boundary box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)
    
    # Corner length
    corner_len = min(w, h) // 5
    corner_len = max(10, min(corner_len, 25))
    
    # Thickness of corners
    t = 3
    
    # Top-Left Corner
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, t, lineType=cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, t, lineType=cv2.LINE_AA)
    
    # Top-Right Corner
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, t, lineType=cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, t, lineType=cv2.LINE_AA)
    
    # Bottom-Left Corner
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, t, lineType=cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, t, lineType=cv2.LINE_AA)
    
    # Bottom-Right Corner
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, t, lineType=cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, t, lineType=cv2.LINE_AA)
    
    # Draw label box
    if label:
        if track_id is not None:
            text = f"ID: {track_id} | {label}"
        else:
            text = label
            
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
        
        # Text background box
        cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1, lineType=cv2.LINE_AA)
        # Text shadow/contrast color (dark background text)
        cv2.putText(img, text, (x1 + 5, y1 - 5), font, font_scale, (0, 0, 0), font_thickness, lineType=cv2.LINE_AA)
        
    return img

def draw_fancy_line(img, p1, p2, label, color=(0, 0, 255), thickness=2, is_crossed=False):
    """
    Draw a neon glowing counting line. If crossed, it glows brighter.
    """
    # Convert points to tuples of ints
    pt1 = (int(p1[0]), int(p1[1]))
    pt2 = (int(p2[0]), int(p2[1]))
    
    if is_crossed:
        # Green neon glow
        glow_color = (0, 255, 0)
        cv2.line(img, pt1, pt2, glow_color, thickness + 4, lineType=cv2.LINE_AA)
        cv2.line(img, pt1, pt2, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    else:
        # Standard line with thin glow
        glow_color = (color[0], color[1], color[2])
        cv2.line(img, pt1, pt2, glow_color, thickness + 2, lineType=cv2.LINE_AA)
        cv2.line(img, pt1, pt2, (255, 255, 255), thickness - 1, lineType=cv2.LINE_AA)
        
    # Text position (midpoint of the line + offset)
    mid_x = (pt1[0] + pt2[0]) // 2
    mid_y = (pt1[1] + pt2[1]) // 2
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    
    # Put text shadow
    cv2.putText(img, label, (mid_x + 10, mid_y - 10), font, font_scale, (0, 0, 0), font_thickness + 1, lineType=cv2.LINE_AA)
    # Put actual text
    text_color = (0, 255, 0) if is_crossed else (255, 255, 255)
    cv2.putText(img, label, (mid_x + 10, mid_y - 10), font, font_scale, text_color, font_thickness, lineType=cv2.LINE_AA)
    
    return img
