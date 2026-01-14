import cv2
import numpy as np
import json
from tkinter import Tk, filedialog

'''
=============================================================================================
    
        MultiDraggablePoints 

=============================================================================================
'''
class MultiDraggablePoints:
    def __init__(self, window_name, radius=5):
        self.window_name = window_name
        self.radius = radius
        self.point_sets = {}  # key: set_id -> np.array
        self.colors = {}      # key: set_id -> BGR color
        self.shapes = {}      # key: set_id -> 'circle' or 'square'
        self.selected_set = None
        self.selected_idx = None
        cv2.setMouseCallback(window_name, self.mouse_callback)

    def add_point_set(self, key, points, color=(0,0,255), shape='circle'):
        self.point_sets[key] = np.array(points, dtype=np.float32)
        self.colors[key] = color
        self.shapes[key] = shape

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            closest_dist = float('inf')
            closest_set = None
            closest_idx = None
            for key, pts in self.point_sets.items():
                distances = np.linalg.norm(pts - [x, y], axis=1)
                idx = np.argmin(distances)
                if distances[idx] < self.radius*2 and distances[idx] < closest_dist:
                    closest_dist = distances[idx]
                    closest_set = key
                    closest_idx = idx
            if closest_set is not None:
                self.selected_set = closest_set
                self.selected_idx = closest_idx
        elif event == cv2.EVENT_LBUTTONUP:
            self.selected_set = None
            self.selected_idx = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.selected_set is not None:
                self.point_sets[self.selected_set][self.selected_idx] = [x, y]

    def draw(self, img):
        for key, pts in self.point_sets.items():
            color = self.colors.get(key, (0,0,255))
            shape = self.shapes.get(key, 'circle')
            for i, (x, y) in enumerate(pts):
                x, y = int(x), int(y)
                if shape == 'circle':
                    cv2.circle(img, (x,y), self.radius, color, -1)
                elif shape == 'square':
                    cv2.rectangle(img, (x-self.radius, y-self.radius), (x+self.radius, y+self.radius), color, -1)
                cv2.putText(img, f"{key}-{i+1}", (x+self.radius+2, y-self.radius-2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # ===============================
    # Save/Load support
    # ===============================
    def get_config(self):
        config = {}
        for key, pts in self.point_sets.items():
            config[key] = {
                "points": pts.tolist(),
                "color": self.colors.get(key, (0,0,255)),
                "shape": self.shapes.get(key, 'circle')
            }
        return config

    def load_config(self, config):
        for key, data in config.items():
            self.point_sets[key] = np.array(data['points'], dtype=np.float32)
            self.colors[key] = tuple(data.get('color', (0,0,255)))
            self.shapes[key] = data.get('shape', 'circle')


'''
=============================================================================================
        Find connected cameras
=============================================================================================
'''
def find_connected_cameras(max_cams=10):
    working = []
    for i in range(max_cams):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            working.append(i)
            cap.release()
    return working


'''
=============================================================================================
        Save / Load configuration
=============================================================================================
'''
def save_configuration(cam_points_all, canvas_points):
    Tk().withdraw()  # Hide main Tkinter window
    file_path = filedialog.asksaveasfilename(defaultextension=".json",
                                             filetypes=[("JSON files","*.json")])
    if file_path:
        config = {"canvas": canvas_points.get_config(), "cameras": {}}
        for cam_id, mdp in cam_points_all.items():
            config["cameras"][str(cam_id)] = mdp.get_config()
        with open(file_path, 'w') as f:
            json.dump(config, f, indent=4)
        print(f"Configuration saved to {file_path}")


def load_configuration(cam_points_all, canvas_points):
    Tk().withdraw()
    file_path = filedialog.askopenfilename(filetypes=[("JSON files","*.json")])
    if file_path:
        with open(file_path, 'r') as f:
            config = json.load(f)
        # Load canvas points
        if "canvas" in config:
            canvas_points.load_config(config["canvas"])
        # Load camera points
        if "cameras" in config:
            for cam_id, cam_config in config["cameras"].items():
                cam_id_int = int(cam_id)
                if cam_id_int in cam_points_all:
                    cam_points_all[cam_id_int].load_config(cam_config)
        print(f"Configuration loaded from {file_path}")


'''
=============================================================================================
        Main function
=============================================================================================
'''
def main():
    camera_indices = find_connected_cameras()
    if not camera_indices:
        print("No cameras found")
        return
    print(f"Found cameras: {camera_indices}")

    caps = {i: cv2.VideoCapture(i) for i in camera_indices}
    cam_windows = {i: f"Camera {i}" for i in camera_indices}
    for win in cam_windows.values():
        cv2.namedWindow(win)

    canvas_w, canvas_h = 1200, 800
    canvas_win = "Top-Down Canvas"
    cv2.namedWindow(canvas_win)

    cam_points_all = {}
    multi_canvas_points = MultiDraggablePoints(canvas_win)

    camera_colors = [
        (0,0,255), (0,255,0), (255,0,0), (0,255,255),
        (255,0,255), (255,255,0), (0,128,255), (0,255,128),
        (255,128,0), (128,255,255), (255,128,255), (255,255,128)
    ]

    for idx, i in enumerate(caps.keys()):
        color = camera_colors[idx % len(camera_colors)]
        ret, frame = caps[i].read()
        if not ret:
            continue
        h, w = frame.shape[:2]

        cam_points_all[i] = MultiDraggablePoints(cam_windows[i])
        cam_points_all[i].add_point_set(f"calib{i}", [[0,0],[w-1,0],[w-1,h-1],[0,h-1]], color=color, shape='circle')
        cam_points_all[i].add_point_set(f"crop{i}", [[0,0],[w-1,0],[w-1,h-1],[0,h-1]], color=color, shape='square')

        offset = np.array([i*50, i*50])
        pts_canvas = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]) + offset
        multi_canvas_points.add_point_set(f"cam{i}", pts_canvas, color=color, shape='circle')

    while True:
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        for i, cap in caps.items():
            ret, frame = cap.read()
            if not ret:
                continue

            cam_display = frame.copy()
            cam_points_all[i].draw(cam_display)
            cv2.imshow(cam_windows[i], cam_display)

            crop_pts = cam_points_all[i].point_sets[f"crop{i}"].astype(np.int32)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [crop_pts], 255)
            cropped = cv2.bitwise_and(frame, frame, mask=mask)

            src_pts = cam_points_all[i].point_sets[f"calib{i}"]
            dst_pts = multi_canvas_points.point_sets[f"cam{i}"]
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(cropped, M, (canvas_w, canvas_h))

            canvas_mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
            canvas[canvas_mask] = warped[canvas_mask]

        multi_canvas_points.draw(canvas)
        cv2.imshow(canvas_win, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):  # Save configuration
            save_configuration(cam_points_all, multi_canvas_points)
        elif key == ord('l'):  # Load configuration
            load_configuration(cam_points_all, multi_canvas_points)

    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
