import cv2
import mss
import numpy as np
import pygetwindow as gw
from typing import Optional


class DirectWindowGrabber:
    
    """
    Grabs BGR frames directly from the Assetto Corsa window using mss.
    """

    def __init__(
        self,
        window_title: str = "Assetto Corsa",
        target_width: int = 640,
        target_height: int = 480,
        title_bar_offset: int = 31,
        border_offset: int = 8,
        fallback_to_primary: bool = False,
    ):
        self.window_title = window_title
        self.target_width = int(target_width)
        
        self.target_height = int(target_height)
        self.title_bar_offset = int(title_bar_offset)
        
        self.border_offset = int(border_offset)
        self.fallback_to_primary = fallback_to_primary

        self.sct = mss.mss()
        self.win = self._find_window()
        self.action_dim = 3 
        
        

    def _find_window(self) -> Optional[gw.Win32Window]:
        
        """
        Prefer an exact title match so folders or Content Manager aren't grabbed.
        """
        
        windows = gw.getWindowsWithTitle(self.window_title)
        exact_matches = []
        partial_matches = []

        for w in windows:
            title = w.title.strip()
            
            if w.isMinimized or w.width <= 200 or w.height <= 200:
                continue
            
            if title == self.window_title:
                exact_matches.append(w)
                
            elif self.window_title in title:
                partial_matches.append(w)


        if exact_matches:
            return exact_matches[0]
        
        if partial_matches:
            return partial_matches[0]
        
        return None


    def _get_monitor_region(self) -> dict:
        
        if self.win is None or self.win.isMinimized:
            self.win = self._find_window()

        if self.win is not None:
            
            try:
                return {
                    "top": max(0, int(self.win.top) + self.title_bar_offset),
                    "left": max(0, int(self.win.left) + self.border_offset),
                    "width": max(1, int(self.win.width) - (2 * self.border_offset)),
                    "height": max(
                        1,
                        int(self.win.height) - self.title_bar_offset - self.border_offset,
                    ),
                }
                
            except gw.PyGetWindowException:
                
                # Window handle went stale (e.g., simulator restarted)
                self.win = self._find_window()
                
                if self.win is not None:
                    return {
                        "top": max(0, int(self.win.top) + self.title_bar_offset),
                        "left": max(0, int(self.win.left) + self.border_offset),
                        "width": max(1, int(self.win.width) - (2 * self.border_offset)),
                        "height": max(
                            1,
                            int(self.win.height) - self.title_bar_offset - self.border_offset,
                        ),
                    }

        if self.fallback_to_primary:
            return self.sct.monitors[1]

        raise RuntimeError(
            f"Could not find an active, unminimised window titled '{self.window_title}'. "
            "Make sure Assetto Corsa is running on track in Windowed mode."
        )
        

    def grab_bgr(self) -> np.ndarray:
        
        """
        Captures the AC window and returns a contiguous (H, W, 3) uint8 BGR array.
        """
        
        monitor = self._get_monitor_region()
        sct_img = self.sct.grab(monitor)

        # Slice BGRA -> BGR and guarantee contiguous uint8 memory for OpenCV
        frame = np.ascontiguousarray(np.asarray(sct_img, dtype=np.uint8)[:, :, :3])

        if (frame.shape[1], frame.shape[0]) != (self.target_width, self.target_height):
            frame = cv2.resize(
                frame,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_AREA,
            )

        return frame


    def close(self):
        
        """
        Release mss screen capture resources.
        """
        
        if getattr(self, "sct", None) is not None:
            self.sct.close()
            self.sct = None