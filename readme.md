#  Fruit Sorter (Camera + YOLO + Dofbot Arm)

This project covers a small GUI application that captures camera frames, runs YOLO detection and uses an Arm controller function on a Dofbot, to sort detected fruits.

**Quick Start**
 - Clone the repo,
  ```bash
  git clone https://github.com/cleantest/Fruit-sorting-with-DofBot
  ```

- Ensure `sort.pt` is in the same folder as fruitsorter.py
- Ensure the dofbot(arm) is connected and accessible.

**Requirements**

- Python 3.8+ (recommended)
- Install required Python packages:

```bash
pip install opencv-python pillow ultralytics
```
- Install `Arm_Lib` as it's required for controlling the physical arm.
```bash
pip install Arm_Lib --break -force
```
 

**Safety and hardware notes**

- Ensure the arm is clear of obstacles before starting, then run the python script.
- `Arm_Lib` APIs are used and expect servo indices and positions as defined in the preset poses. Modify poses with caution.
- Use the GUI `Stop` button before disconnecting hardware if errors occur.


```bash
python3 fruitsorter.py
```

**Execution**

- Opens a simple Tkinter GUI.
- Captures frames from a camera (device index `1` by default).
- Runs detection using `ultralytics` YOLO.
- Draws bounding boxes and labels in the preview.
- Uses `Arm_Lib` to move a robotic arm to a preset left/right box depending on whether the detected label is considered edible.

**Troubleshooting**

- "Cannot open camera" — try a different device index (0/1/2) or verify camera drivers.
- High CPU usage / sluggish interface — ensure threads are working effectively.


Enjoy your sorted edible fruits and throw away the rotten ones, or not!