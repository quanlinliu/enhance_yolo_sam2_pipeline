# Rocket Detect > 2023-06-20 10:43pm
https://universe.roboflow.com/nasaspaceflight/rocket-detect

Provided by a Roboflow user
License: CC BY 4.0

Rocket Detect is the dataset used to train the nueral network behind Autotrack, [NASASpaceflight's](https://www.nasaspaceflight.com/) automated rocket tracking system. Rocket Detect uses three classes:
1. Engine Flames - The fire produced by the rocket
2. Rocket Body - The body of the launch vehicle
3. Space - A tiny spec in the sky that is the rocket after it has ascended into space

Using [YoloV5 and Strongsort](https://github.com/mikel-brostrom/Yolov5_StrongSORT_OSNet), Rocket Detect in its current form has proven sufficient to reliably track a Falcon 9 first stage continuously form launch to landing. It also works on a wide variety of other launch vehicles. The dataset will increase with time to further improve reliablity.