# Hat Cam
Puts virtual hats on people seen by Elegoo car's ESP32 camera.
    python hat_cam.py --source 0 # test with laptop webcam

## Christmas set
    python hat_cam.py --theme christmas    # on by default from Dec 1 to Jan 6
    python hat_cam.py --hat santa          # start with a Christmas hat

Reindeer (antlers, ears and a glowing Rudolph nose), Santa (hat and beard),
Santa hat, beard, elf hat, Christmas star, and mix, with falling snow.
Press `t` (or click the first toolbar button) to switch between the everyday
hats and the Christmas set, and `n` to turn the snow on or off.
Put your own PNGs in `hats/christmas/` to add them to the Christmas set.

## Setup
    pip install --user opencv-python

The distro python3-opencv only works with numpy 1.x; if pip has installed
numpy 2 (matplotlib does), importing cv2 fails with "_ARRAY_API not found".
